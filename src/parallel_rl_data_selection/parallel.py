"""Synchronous trial evaluation on persistent Ray workers.

Each ``TrialWorker`` actor reserves its GPU share once, loads the base model and tokenized
data once, and then runs trials on request; every trial still starts from a fresh LoRA
adapter, head and optimizer (see ``TrialRunner``). ``RayEvaluator`` has the same interface as
``SerialEvaluator``: it takes a whole candidate batch, keeps every worker busy until the
batch is done, and returns results in task order. The caller applies one policy update per
batch, so evaluation stays synchronous.

With ``parallel.address`` set the workers are placed on a running multi-machine Ray cluster.
Every machine then needs this package installed and the data directories at the same
absolute paths, because each worker loads the splits from its own disk.

``SyntheticRunner`` is a model-free stand-in that sleeps for a fixed time and returns a
deterministic reward. It exercises Ray scheduling, overlap and timing on any machine.
"""

from __future__ import annotations

import copy
import os
import socket
import time
from pathlib import Path
from typing import Any

import ray

from .data import ids_digest

RUNNER_KINDS = ("trial", "synthetic")


def absolutize_paths(cfg: dict) -> dict:
    """Resolve data directories so actors do not depend on their working directory."""
    cfg = copy.deepcopy(cfg)
    for section in ("data", "embed", "cluster"):
        if section in cfg and "dir" in cfg[section]:
            cfg[section]["dir"] = str(Path(cfg[section]["dir"]).resolve())
    return cfg


class SyntheticRunner:
    """Model-free trial stand-in: sleeps ``synthetic.trial_s`` and hashes the subset."""

    def __init__(self, cfg: dict) -> None:
        self.trial_s = cfg.get("synthetic", {}).get("trial_s", 0.5)
        self.load_seconds = 0.0
        self.tokenize_seconds = 0.0

    def run(self, example_ids: list[str], train_steps: int, seed: int) -> dict[str, Any]:
        started_at = time.time()
        t0 = time.perf_counter()
        time.sleep(self.trial_s)
        digest = ids_digest(sorted(example_ids))
        reward = (int(digest, 16) % 10_000) / 10_000
        total = time.perf_counter() - t0
        return {
            "seed": seed,
            "train_steps": train_steps,
            "subset_size": len(example_ids),
            "subset_sha256_16": digest,
            "val_macro_f1": reward,
            "val_accuracy": reward,
            "setup_s": 0.0,
            "train_s": total,
            "eval_s": 0.0,
            "total_s": total,
            "peak_mem_gb": None,
            "device": "cpu",
            "gpu_name": None,
            "host": socket.gethostname(),
            "started_at": started_at,
            "ended_at": time.time(),
        }


def make_runner(cfg: dict, kind: str):
    if kind == "synthetic":
        return SyntheticRunner(cfg)
    if kind == "trial":
        from .trial import TrialRunner

        return TrialRunner(cfg)
    raise ValueError(f"runner kind must be one of {RUNNER_KINDS}")


@ray.remote
class TrialWorker:
    def __init__(self, cfg: dict, worker_id: int, runner_kind: str, num_threads: int) -> None:
        import torch

        if num_threads:
            torch.set_num_threads(num_threads)
        self.worker_id = worker_id
        t0 = time.perf_counter()
        self.runner = make_runner(cfg, runner_kind)
        self.startup_s = time.perf_counter() - t0

    def info(self) -> dict[str, Any]:
        return {
            "worker_id": self.worker_id,
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "node_id": ray.get_runtime_context().get_node_id(),
            "gpu_ids": [str(g) for g in ray.get_gpu_ids()],
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "startup_s": self.startup_s,
            "model_load_s": getattr(self.runner, "load_seconds", None),
            "tokenize_s": getattr(self.runner, "tokenize_seconds", None),
        }

    def run(self, example_ids: list[str], train_steps: int, seed: int) -> dict[str, Any]:
        rec = self.runner.run(example_ids, train_steps, seed)
        rec.update(worker_id=self.worker_id, pid=os.getpid())
        return rec


class RayEvaluator:
    def __init__(
        self,
        cfg: dict,
        num_workers: int,
        gpus_per_worker: float = 1.0,
        cpus_per_worker: int = 4,
        runner_kind: str = "trial",
        address: str | None = None,
    ) -> None:
        """``address`` joins a running Ray cluster ("auto" or "host:port", started with
        ``ray start``) so workers can sit on other machines; None starts Ray on this one."""
        if num_workers < 1:
            raise ValueError("num_workers must be at least 1")
        if not ray.is_initialized():
            if address:
                ray.init(address=address, configure_logging=False)
            else:
                ray.init(include_dashboard=False, configure_logging=False)
        resources = ray.cluster_resources()
        need_gpu = num_workers * gpus_per_worker
        if need_gpu > resources.get("GPU", 0) + 1e-9:
            raise RuntimeError(
                f"{num_workers} workers x {gpus_per_worker} GPU need {need_gpu:g} GPUs but Ray "
                f"sees {resources.get('GPU', 0):g}. Use fewer workers, or set "
                "parallel.gpus_per_worker below 1 to share a GPU (a contention experiment, "
                "not a one-GPU-per-worker speedup)."
            )
        need_cpu = num_workers * cpus_per_worker
        if need_cpu > resources.get("CPU", 0) + 1e-9:
            raise RuntimeError(
                f"{num_workers} workers x {cpus_per_worker} CPUs exceed the {resources.get('CPU', 0):g} Ray CPUs"
            )

        cfg = absolutize_paths(cfg)
        self.num_workers = num_workers
        self.gpus_per_worker = gpus_per_worker
        t0 = time.perf_counter()
        self.workers = [
            TrialWorker.options(num_gpus=gpus_per_worker, num_cpus=cpus_per_worker).remote(
                cfg, i, runner_kind, cpus_per_worker
            )
            for i in range(num_workers)
        ]
        self.worker_info = ray.get([w.info.remote() for w in self.workers])
        self.num_nodes = len({w["node_id"] for w in self.worker_info})
        self.startup_s = time.perf_counter() - t0
        self.last_batch_stats: dict[str, Any] | None = None

    def evaluate(self, tasks: list) -> list[dict[str, Any]]:
        """Run every task, handing the next one to whichever worker frees up first."""
        batch_started_at = time.time()
        results: list[dict[str, Any] | None] = [None] * len(tasks)
        pending: dict[Any, tuple[int, int, float]] = {}
        next_task = 0

        def submit(worker: int, index: int) -> None:
            t = tasks[index]
            ref = self.workers[worker].run.remote(t.example_ids, t.train_steps, t.seed)
            pending[ref] = (worker, index, time.time())

        for worker in range(min(self.num_workers, len(tasks))):
            submit(worker, next_task)
            next_task += 1
        while pending:
            (ref,), _ = ray.wait(list(pending), num_returns=1)
            worker, index, submitted_at = pending.pop(ref)
            rec = ray.get(ref)
            rec.update(
                submitted_at=submitted_at,
                returned_at=time.time(),
                dispatch_s=rec["started_at"] - submitted_at,
            )
            results[index] = rec
            if next_task < len(tasks):
                submit(worker, next_task)
                next_task += 1

        wall = time.time() - batch_started_at
        busy = [
            sum(r["ended_at"] - r["started_at"] for r in results if r["worker_id"] == w)
            for w in range(self.num_workers)
        ]
        self.last_batch_stats = {
            "batch_started_at": batch_started_at,
            "batch_wall_s": wall,
            "worker_busy_s": busy,
            "worker_idle_s": [wall - b for b in busy],
            "overlap": overlap_stats(results),
        }
        return results

    def shutdown(self) -> None:
        for w in self.workers:
            ray.kill(w)
        self.workers = []


def overlap_stats(records: list[dict[str, Any]]) -> dict[str, float]:
    """Time during which two or more trials ran at once, from trial timestamps."""
    events = sorted(
        [(r["started_at"], 1) for r in records] + [(r["ended_at"], -1) for r in records]
    )
    running, last, overlap = 0, None, 0.0
    for t, delta in events:
        if last is not None and running >= 2:
            overlap += t - last
        running += delta
        last = t
    span = max(r["ended_at"] for r in records) - min(r["started_at"] for r in records)
    return {
        "span_s": span,
        "overlap_s": overlap,
        "overlap_fraction": overlap / span if span > 0 else 0.0,
        "busy_s": sum(r["ended_at"] - r["started_at"] for r in records),
    }

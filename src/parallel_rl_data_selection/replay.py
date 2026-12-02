"""Replay one predetermined candidate set on different Ray worker counts.

The candidates are sampled once from a uniform cluster policy with fixed trial seeds and saved,
then evaluated in synchronous batches of ``search.batch_size`` with each worker count in
``replay.workers``. The report checks that

  * every run completed the same trials,
  * per-candidate rewards agree with the first worker count within ``replay.tolerance``,
  * trial timestamps overlap on multi-worker runs,

and records evaluation wall time, speedup relative to the first worker count, worker idle time
and dispatch overhead. Worker startup (model loading) is timed separately and excluded from the
evaluation wall time.

Outputs in ``<replay.output_dir>/seed<seed>[_synthetic]/``: ``candidates.json``,
``w<n>.jsonl`` (trial records), ``w<n>_batches.jsonl`` and ``report.json``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .policy import ClusterPolicy, build_subset, capacities
from .search import Task, trial_seed


def replay_tasks(cfg: dict, members: dict[int, list[str]], subset_size: int) -> list[dict[str, Any]]:
    """Fixed candidates from a uniform cluster policy (the RL policy's starting point)."""
    per_cluster = cfg["search"].get("examples_per_cluster")
    policy = ClusterPolicy(capacities(members, per_cluster))
    gen = torch.Generator().manual_seed(cfg["seed"] + 1)  # distinct from the search stream
    out = []
    for i in range(cfg["replay"]["num_candidates"]):
        seed = trial_seed(cfg["seed"], 50_000 + i)
        clusters, _ = policy.sample(subset_size, gen)
        ids = build_subset(clusters, members, subset_size, seed, per_cluster)
        out.append({"index": i, "seed": seed, "clusters": clusters, "example_ids": ids})
    return out


def run_replay(cfg: dict, evaluator, candidates: list[dict], train_steps: int) -> dict[str, Any]:
    batch = cfg["search"]["batch_size"]
    records, batches = [], []
    t0 = time.perf_counter()
    for start in range(0, len(candidates), batch):
        chunk = candidates[start : start + batch]
        results = evaluator.evaluate(
            [Task(c["example_ids"], train_steps, c["seed"]) for c in chunk]
        )
        for c, rec in zip(chunk, results):
            records.append({"index": c["index"], **rec})
        batches.append(evaluator.last_batch_stats)
    return {"wall_s": time.perf_counter() - t0, "records": records, "batches": batches}


def compare(runs: dict[int, dict], tolerance: float) -> dict[str, Any]:
    from .parallel import overlap_stats

    ref_n = min(runs)
    ref = {r["index"]: r["val_macro_f1"] for r in runs[ref_n]["records"]}
    report: dict[str, Any] = {"reference_workers": ref_n, "tolerance": tolerance, "runs": {}}
    for n, run in sorted(runs.items()):
        rewards = {r["index"]: r["val_macro_f1"] for r in run["records"]}
        diffs = [abs(rewards[i] - ref[i]) for i in sorted(ref)] if set(rewards) == set(ref) else None
        idle = [s for b in run["batches"] for s in b["worker_idle_s"]]
        report["runs"][n] = {
            "workers": n,
            "trials": len(run["records"]),
            "same_trials_as_reference": set(rewards) == set(ref),
            "eval_wall_s": run["wall_s"],
            "speedup_vs_reference": runs[ref_n]["wall_s"] / run["wall_s"],
            "startup_s": run["startup_s"],
            "max_abs_reward_diff": max(diffs) if diffs else None,
            "mean_abs_reward_diff": float(np.mean(diffs)) if diffs else None,
            "within_tolerance": bool(diffs is not None and max(diffs) <= tolerance),
            "trial_s_mean": float(np.mean([r["total_s"] for r in run["records"]])),
            "dispatch_s_mean": float(np.mean([r["dispatch_s"] for r in run["records"]])),
            "worker_idle_s_total": float(sum(idle)),
            "overlap": overlap_stats(run["records"]),
            "batch_overlap_fraction": [b["overlap"]["overlap_fraction"] for b in run["batches"]],
            "gpu_ids": [w["gpu_ids"] for w in run["worker_info"]],
        }
    multi = [r for r in report["runs"].values() if r["workers"] > 1]
    report["checks"] = {
        "same_trials": all(r["same_trials_as_reference"] for r in report["runs"].values()),
        "rewards_within_tolerance": all(r["within_tolerance"] for r in report["runs"].values()),
        "multi_worker_trials_overlap": all(r["overlap"]["overlap_s"] > 0 for r in multi) if multi else None,
    }
    return report


def main() -> None:
    from .cluster import cluster_pool, load_clusters
    from .config import load_config
    from .data import load_split, prepare_splits
    from .embed import embed_pool
    from .parallel import RayEvaluator
    from .pilot import subset_size as resolve_subset_size

    p = argparse.ArgumentParser(description="Replay fixed candidates on 1 vs N Ray workers.")
    p.add_argument("--config", default="configs/search.yaml")
    p.add_argument("--runner", choices=("trial", "synthetic"), default="trial")
    p.add_argument("--force", action="store_true")
    p.add_argument("overrides", nargs="*")
    args = p.parse_args()
    cfg = load_config(args.config, args.overrides)
    rcfg, pcfg = cfg["replay"], cfg["parallel"]

    out_dir = Path(rcfg["output_dir"]) / (
        f"seed{cfg['seed']}"
        + ("_cluster" if pcfg.get("address") else "")
        + ("_synthetic" if args.runner == "synthetic" else "")
    )
    if out_dir.exists():
        if not args.force:
            raise SystemExit(f"{out_dir} exists; pass --force to overwrite")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    prepare_splits(cfg)
    embed_pool(cfg)
    cluster_pool(cfg)
    members = load_clusters(cfg)
    size = resolve_subset_size(cfg, len(load_split(cfg, "pool")))
    candidates = replay_tasks(cfg, members, size)
    (out_dir / "candidates.json").write_text(json.dumps(candidates))

    runs = {}
    for n in rcfg["workers"]:
        t0 = time.perf_counter()
        ev = RayEvaluator(
            cfg,
            n,
            gpus_per_worker=pcfg["gpus_per_worker"],
            cpus_per_worker=pcfg["cpus_per_worker"],
            runner_kind=args.runner,
            address=pcfg.get("address"),
        )
        startup = time.perf_counter() - t0
        try:
            run = run_replay(cfg, ev, candidates, cfg["search"]["train_steps"])
        finally:
            ev.shutdown()
        run.update(startup_s=startup, worker_info=ev.worker_info)
        runs[n] = run
        with open(out_dir / f"w{n}.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in run["records"])
        with open(out_dir / f"w{n}_batches.jsonl", "w") as f:
            f.writelines(json.dumps(b) + "\n" for b in run["batches"])
        print(f"workers={n} eval_wall={run['wall_s']:.1f}s startup={startup:.1f}s", flush=True)

    report = compare(runs, rcfg["tolerance"])
    report.update(
        runner=args.runner,
        gpus_per_worker=pcfg["gpus_per_worker"],
        num_candidates=len(candidates),
        batch_size=cfg["search"]["batch_size"],
        train_steps=cfg["search"]["train_steps"],
        subset_size=size,
        config=cfg,
        overrides=args.overrides,
    )
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"checks": report["checks"], "runs": {
        n: {k: r[k] for k in ("eval_wall_s", "speedup_vs_reference", "max_abs_reward_diff", "within_tolerance")}
        for n, r in report["runs"].items()
    }}, indent=2))
    print(f"report -> {out_dir / 'report.json'}")


if __name__ == "__main__":
    main()

"""Synchronous subset search: cluster-policy REINFORCE or size-matched random search.

Each update generates a fixed batch of candidates from one policy snapshot, hands the whole
batch to an evaluator, and (for RL) applies one policy update once every result is back.
Both methods use the same candidate budget, subset size, train steps and trial seeds, so
they differ only in how subsets are chosen.

Outputs in ``<search.output_dir>/<run>_seed<seed>_<evaluator>/``, where ``<run>`` is
``rl-weights``, ``rl`` (quota construction) or ``random``:
  trials.jsonl      one record per candidate (clusters or per-cluster counts and log-weights,
                    log probs, reward, timings, worker)
  updates.jsonl     one record per batch (rewards, policy entropy, top clusters, logits)
  candidates/       example IDs of every candidate (``<index>.json``)
  winner.json       best candidate by validation macro-F1
  policy_subset.json  (weights construction) one subset drawn from the final mean policy
  summary.json      wall-clock time, trial count, best score, preprocessing timings, config
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch

from .data import ids_digest
from .policy import (
    Candidate,
    ClusterPolicy,
    WeightPolicy,
    build_subset,
    build_weighted_subset,
    capacities,
    reinforce_update,
)

METHODS = ("rl", "random")
CONSTRUCTIONS = ("quota", "weights")
POLICY_SUBSET_INDEX = 90_000  # trial-seed index of the subset drawn from the final policy


def construction(cfg: dict) -> str:
    """How the RL policy builds subsets: ``quota`` (pick clusters) or ``weights``."""
    name = cfg.get("search", {}).get("construction") or "quota"
    if name not in CONSTRUCTIONS:
        raise ValueError(f"search.construction must be one of {CONSTRUCTIONS}, got {name!r}")
    return name


def run_name(cfg: dict, method: str) -> str:
    """Run-directory prefix; weight-based RL runs are kept apart from quota-based ones."""
    return "rl-weights" if method == "rl" and construction(cfg) == "weights" else method


@dataclass
class Task:
    example_ids: list[str]
    train_steps: int
    seed: int


class Evaluator(Protocol):
    num_workers: int

    def evaluate(self, tasks: list[Task]) -> list[dict[str, Any]]:
        """Return one trial record per task, in task order."""


class SerialEvaluator:
    """Runs every task on one resident ``TrialRunner``."""

    num_workers = 1

    def __init__(self, runner) -> None:
        self.runner = runner

    def evaluate(self, tasks: list[Task]) -> list[dict[str, Any]]:
        return [
            {**self.runner.run(t.example_ids, t.train_steps, t.seed), "worker_id": 0}
            for t in tasks
        ]


def search_seed(cfg: dict) -> int:
    """Seed of the search (policy sampling, random baseline, trial seeds).

    ``search.seed`` varies the search while splits and clusters stay on the top-level seed.
    """
    seed = cfg.get("search", {}).get("seed")
    return cfg["seed"] if seed is None else seed


def trial_seed(run_seed: int, index: int) -> int:
    """Seed of candidate ``index``; shared by every method for a given run seed."""
    return run_seed * 100_000 + index


def run_search(
    cfg: dict,
    method: str,
    evaluator: Evaluator,
    members: dict[int, list[str]],
    out_dir: Path,
    subset_size: int,
    reward_key: str = "val_macro_f1",
) -> dict[str, Any]:
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    scfg = cfg["search"]
    batch, updates = scfg["batch_size"], scfg["num_updates"]
    if batch < 2:
        raise ValueError("search.batch_size must be at least 2 for a batch-mean baseline")
    seed = search_seed(cfg)
    ref = scfg.get("reference_score")

    per_cluster = scfg.get("examples_per_cluster")
    pool_ids = np.array(sorted(i for ids in members.values() for i in ids))
    weighted = method == "rl" and construction(cfg) == "weights"
    if weighted:
        policy = WeightPolicy(capacities(members, None), scfg.get("weight_sigma", 0.7))
    else:
        policy = ClusterPolicy(capacities(members, per_cluster))
    initial_probs = policy.probs().detach().tolist()
    initial_entropy = float(policy.entropy())
    optimizer = torch.optim.Adam(policy.parameters(), lr=scfg["policy_lr"])
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)

    (out_dir / "candidates").mkdir(parents=True, exist_ok=True)
    trials_f = open(out_dir / "trials.jsonl", "a")
    updates_f = open(out_dir / "updates.jsonl", "a")
    best: dict[str, Any] | None = None
    search_start = time.time()
    t_search = time.perf_counter()
    try:
        for u in range(updates):
            t_gen = time.perf_counter()
            entropy_snapshot = float(policy.entropy())
            cands = []
            for j in range(batch):
                index = u * batch + j
                cseed = trial_seed(seed, index)
                if weighted:
                    z = policy.sample(gen)
                    ids, counts = build_weighted_subset(z, members, subset_size, cseed)
                    cands.append(
                        Candidate(
                            index,
                            cseed,
                            ids,
                            step_log_probs=[float(policy.log_prob(z))],
                            log_weights=z,
                            cluster_counts=counts,
                        )
                    )
                elif method == "rl":
                    clusters, step_lp = policy.sample(subset_size, gen)
                    ids = build_subset(clusters, members, subset_size, cseed, per_cluster)
                    cands.append(Candidate(index, cseed, ids, clusters, step_lp))
                else:
                    ids = sorted(rng.choice(pool_ids, size=subset_size, replace=False).tolist())
                    cands.append(Candidate(index, cseed, ids))
            gen_s = time.perf_counter() - t_gen

            t_eval = time.perf_counter()
            results = evaluator.evaluate(
                [Task(c.example_ids, scfg["train_steps"], c.seed) for c in cands]
            )
            eval_wall_s = time.perf_counter() - t_eval
            rewards = [r[reward_key] for r in results]

            t_upd = time.perf_counter()
            stats: dict[str, Any] = {}
            if method == "rl":
                stats = reinforce_update(
                    policy,
                    optimizer,
                    cands,
                    rewards,
                    normalize=scfg["normalize_advantage"],
                    entropy_coef=scfg["entropy_coef"],
                )
            update_s = time.perf_counter() - t_upd

            for c, res, reward in zip(cands, results, rewards):
                (out_dir / "candidates" / f"{c.index:05d}.json").write_text(
                    json.dumps(c.example_ids)
                )
                rec = {
                    "method": method,
                    "update": u,
                    "index": c.index,
                    "trial_seed": c.seed,
                    "clusters": c.clusters,
                    "cluster_counts": c.cluster_counts,
                    "log_weights": c.log_weights,
                    "step_log_probs": c.step_log_probs or None,
                    "log_prob": c.log_prob if c.action is not None else None,
                    "reward": reward,
                    "reward_minus_ref": None if ref is None else reward - ref,
                    **{k: v for k, v in res.items() if k != "seed"},
                }
                trials_f.write(json.dumps(rec) + "\n")
                if best is None or reward > best["reward"]:
                    best = {**rec, "example_ids": c.example_ids}

            probs = policy.probs().detach()
            top = torch.topk(probs, k=min(5, policy.k))
            n_live = int((policy.sizes > 0).sum())
            entropy_after = float(policy.entropy())
            updates_f.write(
                json.dumps(
                    {
                        "method": method,
                        "update": u,
                        "rewards": rewards,
                        "reward_mean": float(np.mean(rewards)),
                        "reward_max": float(np.max(rewards)),
                        "best_so_far": best["reward"],
                        "policy_entropy": entropy_snapshot,
                        "policy_entropy_after": entropy_after,
                        "policy_entropy_max": math.log(n_live),
                        "kl_from_prior": float(policy.kl_from_prior()) if weighted else None,
                        "top_clusters": top.indices.tolist(),
                        "top_probs": top.values.tolist(),
                        "logits": policy.logits.detach().tolist(),
                        "generate_s": gen_s,
                        "evaluate_wall_s": eval_wall_s,
                        "policy_update_s": update_s,
                        "batch_stats": getattr(evaluator, "last_batch_stats", None),
                        **stats,
                    }
                )
                + "\n"
            )
            trials_f.flush()
            updates_f.flush()
            print(
                f"[{method}] update {u + 1}/{updates} rewards="
                + ",".join(f"{r:.4f}" for r in rewards)
                + f" best={best['reward']:.4f} entropy={entropy_after:.3f}/{math.log(n_live):.3f}"
                + f" eval={eval_wall_s:.1f}s",
                flush=True,
            )
    finally:
        trials_f.close()
        updates_f.close()
    search_s = time.perf_counter() - t_search

    winner = {
        "index": best["index"],
        "reward": best["reward"],
        "clusters": best["clusters"],
        "cluster_counts": best["cluster_counts"],
        "trial_seed": best["trial_seed"],
        "subset_sha256_16": ids_digest(sorted(best["example_ids"])),
        "example_ids": sorted(best["example_ids"]),
    }
    (out_dir / "winner.json").write_text(json.dumps(winner))
    if weighted:
        # One subset drawn from the final mean policy: what the learned weights select
        # without picking the best of many noisy validation scores.
        ids, counts = build_weighted_subset(
            policy.logits.detach().tolist(),
            members,
            subset_size,
            trial_seed(seed, POLICY_SUBSET_INDEX),
        )
        (out_dir / "policy_subset.json").write_text(
            json.dumps({"cluster_counts": counts, "example_ids": sorted(ids)})
        )
    summary = {
        "method": method,
        "seed": seed,
        "num_workers": evaluator.num_workers,
        "trials": batch * updates,
        "batch_size": batch,
        "num_updates": updates,
        "subset_size": subset_size,
        "construction": construction(cfg) if method == "rl" else None,
        "examples_per_cluster": None if weighted else per_cluster,
        "weight_sigma": policy.sigma if weighted else None,
        "train_steps": scfg["train_steps"],
        "search_started_at": search_start,
        "search_wall_s": search_s,
        "best_index": best["index"],
        "best_reward": best["reward"],
        "initial_policy_entropy": initial_entropy,
        "final_policy_entropy": float(policy.entropy()),
        "final_kl_from_prior": float(policy.kl_from_prior()) if weighted else None,
        "initial_policy_probs": initial_probs,
        "final_policy_probs": policy.probs().detach().tolist(),
    }
    return summary


def main() -> None:
    from .cluster import cluster_pool, load_clusters
    from .config import load_config
    from .data import load_split, prepare_splits
    from .embed import embed_pool
    from .pilot import subset_size as resolve_subset_size

    p = argparse.ArgumentParser(description="Run RL or random subset search.")
    p.add_argument("--config", default="configs/search.yaml")
    p.add_argument("--method", choices=METHODS, required=True)
    p.add_argument(
        "--evaluator",
        choices=("serial", "ray"),
        default="serial",
        help="serial: one in-process runner; ray: persistent Ray workers",
    )
    p.add_argument("--workers", type=int, default=1, help="Ray workers (with --evaluator ray)")
    p.add_argument(
        "--runner",
        choices=("trial", "synthetic"),
        default="trial",
        help="synthetic: model-free stand-in for testing Ray scheduling",
    )
    p.add_argument("--force", action="store_true", help="overwrite an existing run directory")
    p.add_argument("overrides", nargs="*")
    args = p.parse_args()
    cfg = load_config(args.config, args.overrides)
    if args.evaluator == "serial" and (args.workers != 1 or args.runner != "trial"):
        p.error("--workers and --runner synthetic need --evaluator ray")

    tag = "serial" if args.evaluator == "serial" else f"ray{args.workers}"
    if args.evaluator == "ray" and cfg["parallel"].get("address"):
        tag += "_cluster"
    if args.runner == "synthetic":
        tag += "_synthetic"
    out_dir = (
        Path(cfg["search"]["output_dir"])
        / f"{run_name(cfg, args.method)}_seed{search_seed(cfg)}_{tag}"
    )
    if out_dir.exists():
        if not args.force:
            raise SystemExit(f"{out_dir} exists; pass --force to overwrite")
        shutil.rmtree(out_dir)

    prepare_splits(cfg)
    embed_pool(cfg)
    cluster_pool(cfg)
    members = load_clusters(cfg)
    size = resolve_subset_size(cfg, len(load_split(cfg, "pool")))

    t0 = time.perf_counter()
    if args.evaluator == "serial":
        from .trial import TrialRunner

        runner = TrialRunner(cfg)
        evaluator = SerialEvaluator(runner)
        worker_info = [
            {
                "worker_id": 0,
                "model_load_s": runner.load_seconds,
                "tokenize_s": runner.tokenize_seconds,
            }
        ]
    else:
        from .parallel import RayEvaluator

        pcfg = cfg["parallel"]
        evaluator = RayEvaluator(
            cfg,
            args.workers,
            gpus_per_worker=pcfg["gpus_per_worker"],
            cpus_per_worker=pcfg["cpus_per_worker"],
            runner_kind=args.runner,
            address=pcfg.get("address"),
        )
        worker_info = evaluator.worker_info
    evaluator_startup_s = time.perf_counter() - t0

    try:
        summary = run_search(cfg, args.method, evaluator, members, out_dir, size)
    finally:
        if hasattr(evaluator, "shutdown"):
            evaluator.shutdown()
    preprocessing = {
        name: json.loads((Path(cfg[name]["dir"]) / "meta.json").read_text())
        for name in ("embed", "cluster")
    }
    manifest = json.loads((Path(cfg["data"]["dir"]) / "manifest.json").read_text())
    noisy = manifest.get("noisy_clusters")
    if noisy and args.method == "rl":
        # Share of the policy's cluster weight on the clusters that hold the label noise.
        summary["noisy_cluster_mass"] = {
            "initial": sum(summary["initial_policy_probs"][c] for c in noisy),
            "final": sum(summary["final_policy_probs"][c] for c in noisy),
        }
    summary.update(
        evaluator=args.evaluator,
        runner=args.runner,
        gpus_per_worker=getattr(evaluator, "gpus_per_worker", None),
        evaluator_startup_s=evaluator_startup_s,
        worker_info=worker_info,
        embed_encode_s=preprocessing["embed"]["encode_s"],
        embed_device=preprocessing["embed"]["device"],
        cluster_fit_s=preprocessing["cluster"]["fit_s"],
        cluster_device=preprocessing["cluster"]["device"],
        config=cfg,
        overrides=args.overrides,
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("config", "initial_policy_probs", "final_policy_probs")}, indent=2))


if __name__ == "__main__":
    main()

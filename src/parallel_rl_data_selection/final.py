"""Final evaluation: retrain selected subsets with one recipe and score on the official test set.

Sources:
  <search run dir>  the validation winner of each search run (RL or random search, any evaluator)
  random_single     one uniform random subset of the same size, no search
  full              the whole training pool (an upper reference, usually one seed)

Every source is retrained from the same base checkpoint with a fresh LoRA adapter, using the
``final`` section of the config (merged over ``train``) and the seeds in ``final.seeds``.
Records are appended to ``<final.output_dir>/records.jsonl``; (source, seed) pairs already
present are skipped, so an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .config import deep_merge

FINAL_SEED_OFFSET = 900_000  # keeps final-training seeds apart from search trial seeds


def final_steps(n_examples: int, epochs: float, batch_size: int) -> int:
    return max(1, math.ceil(epochs * n_examples / batch_size))


def discover_search_runs(search_dir: Path) -> list[Path]:
    """Search run directories with a winner, excluding model-free synthetic runs."""
    return sorted(
        d
        for d in search_dir.glob("*")
        if (d / "winner.json").exists() and not d.name.endswith("_synthetic")
    )


def load_done(path: Path) -> set[tuple[str, int]]:
    if not path.exists():
        return set()
    return {(r["source"], r["final_seed"]) for r in map(json.loads, path.read_text().splitlines())}


def build_sources(
    cfg: dict, runs: list[Path], pool_ids: list[str], subset_size: int, skip_full: bool
) -> list[dict[str, Any]]:
    sources = []
    for run in runs:
        winner = json.loads((run / "winner.json").read_text())
        summary_path = run / "summary.json"
        summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
        sources.append(
            {
                "source": run.name,
                "kind": "search_winner",
                "method": summary.get("method"),
                "evaluator": summary.get("evaluator"),
                "num_workers": summary.get("num_workers"),
                "search_val_macro_f1": winner["reward"],
                "example_ids": winner["example_ids"],
            }
        )
        policy_path = run / "policy_subset.json"
        if policy_path.exists():
            sources.append(
                {
                    "source": f"{run.name}_policy",
                    "kind": "policy_mean",
                    "method": summary.get("method"),
                    "evaluator": summary.get("evaluator"),
                    "num_workers": summary.get("num_workers"),
                    "example_ids": json.loads(policy_path.read_text())["example_ids"],
                }
            )
    rng = np.random.default_rng(cfg["seed"] + 2)
    sources.append(
        {
            "source": "random_single",
            "kind": "random_single",
            "example_ids": sorted(rng.choice(pool_ids, size=subset_size, replace=False).tolist()),
        }
    )
    if not skip_full:
        sources.append({"source": "full", "kind": "full", "example_ids": list(pool_ids)})
    return sources


def main() -> None:
    from .config import load_config
    from .data import ids_digest, load_split, prepare_splits
    from .pilot import subset_size as resolve_subset_size

    p = argparse.ArgumentParser(description="Retrain selected subsets and score on the test set.")
    p.add_argument("--config", default="configs/search.yaml")
    p.add_argument("--runs", nargs="*", help="search run dirs (default: all under search.output_dir)")
    p.add_argument("--skip-full", action="store_true", help="skip the full-data reference")
    p.add_argument("overrides", nargs="*")
    args = p.parse_args()
    cfg = load_config(args.config, args.overrides)
    fcfg = cfg["final"]
    run_cfg = {**cfg, "train": deep_merge(cfg["train"], fcfg.get("train", {}))}

    prepare_splits(cfg)
    runs = [Path(r) for r in args.runs] if args.runs else discover_search_runs(
        Path(cfg["search"]["output_dir"])
    )
    pool_ids = load_split(cfg, "pool")["id"].tolist()
    size = resolve_subset_size(cfg, len(pool_ids))
    sources = build_sources(cfg, runs, pool_ids, size, args.skip_full)

    out_dir = Path(fcfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    records_path = out_dir / "records.jsonl"
    done = load_done(records_path)
    jobs = []
    for src in sources:
        seeds = fcfg["full_data_seeds"] if src["kind"] == "full" else fcfg["seeds"]
        for s in seeds:
            if (src["source"], s) in done:
                print(f"skip {src['source']} seed={s} (already recorded)")
            else:
                jobs.append((src, s))
    if not jobs:
        print("nothing to do")
        return

    from .trial import TrialRunner

    runner = TrialRunner(run_cfg, eval_splits=("val", "test"))
    bs = run_cfg["train"]["batch_size"]
    for src, s in jobs:
        n = len(src["example_ids"])
        epochs = fcfg["full_data_epochs"] if src["kind"] == "full" else fcfg["epochs"]
        steps = final_steps(n, epochs, bs)
        if src["kind"] == "full" and fcfg.get("full_data_max_steps"):
            steps = min(steps, fcfg["full_data_max_steps"])
        print(f"train {src['source']} seed={s} n={n} steps={steps}", flush=True)
        rec = runner.run(src["example_ids"], train_steps=steps, seed=FINAL_SEED_OFFSET + s)
        rec.update(
            {k: v for k, v in src.items() if k != "example_ids"},
            final_seed=s,
            subset_sha256_16=ids_digest(sorted(src["example_ids"])),
            final_epochs=epochs,
            config=args.config,
            overrides=args.overrides,
        )
        with open(records_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(
            f"  test macroF1={rec['test_macro_f1']:.4f} acc={rec['test_accuracy']:.4f} "
            f"val macroF1={rec['val_macro_f1']:.4f} ({rec['total_s']:.0f}s)",
            flush=True,
        )
    print(f"records -> {records_path}")


if __name__ == "__main__":
    main()

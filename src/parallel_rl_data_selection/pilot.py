"""Day 1-2 pilot: time LoRA trials on one GPU and project the search trial budget.

Runs every (train_steps, seed) pair from the config on one fixed random subset, appends one
JSON record per trial, and writes a summary with per-setting means and the number of trials
that fit in ``pilot.search_budget_hours`` on one and two workers.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import numpy as np

from .config import load_config
from .data import load_split, prepare_splits


def subset_size(cfg: dict, pool_n: int) -> int:
    explicit = cfg["train"].get("subset_size")
    return int(explicit) if explicit else round(cfg["train"]["subset_fraction"] * pool_n)


def summarize(records: list[dict], budget_hours: float) -> list[dict]:
    rows = []
    for steps in sorted({r["train_steps"] for r in records}):
        group = [r for r in records if r["train_steps"] == steps]
        f1s = [r["val_macro_f1"] for r in group]
        total = statistics.mean(r["total_s"] for r in group)
        mems = [r["peak_mem_gb"] for r in group if r["peak_mem_gb"] is not None]
        rows.append(
            {
                "train_steps": steps,
                "n_trials": len(group),
                "val_macro_f1_mean": statistics.mean(f1s),
                "val_macro_f1_std": statistics.stdev(f1s) if len(f1s) > 1 else None,
                "total_s_mean": total,
                "train_s_mean": statistics.mean(r["train_s"] for r in group),
                "eval_s_mean": statistics.mean(r["eval_s"] for r in group),
                "peak_mem_gb_max": max(mems) if mems else None,
                "trials_in_budget_1_worker": int(budget_hours * 3600 // total),
                "trials_in_budget_2_workers": int(2 * budget_hours * 3600 // total),
            }
        )
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description="Run the day 1-2 LoRA timing pilot.")
    p.add_argument("--config", default="configs/pilot.yaml")
    p.add_argument("overrides", nargs="*", help="dotted overrides, e.g. pilot.train_steps=[20]")
    args = p.parse_args()
    cfg = load_config(args.config, args.overrides)

    prepare_splits(cfg)
    from .trial import TrialRunner  # heavy imports after splits exist

    runner = TrialRunner(cfg)
    print(
        f"device={runner.device} model_load={runner.load_seconds:.1f}s "
        f"tokenize={runner.tokenize_seconds:.1f}s"
    )

    pool_ids = load_split(cfg, "pool")["id"].to_numpy()
    size = subset_size(cfg, len(pool_ids))
    subset = np.random.default_rng(cfg["seed"]).choice(pool_ids, size=size, replace=False).tolist()

    out = Path(cfg["pilot"]["output"])
    out.parent.mkdir(parents=True, exist_ok=True)
    records = []
    for steps in cfg["pilot"]["train_steps"]:
        for seed in cfg["pilot"]["seeds"]:
            rec = runner.run(subset, train_steps=steps, seed=seed)
            rec.update(
                config=args.config,
                overrides=args.overrides,
                model=cfg["model"]["name"],
                model_load_s=runner.load_seconds,
                tokenize_s=runner.tokenize_seconds,
            )
            records.append(rec)
            with open(out, "a") as f:
                f.write(json.dumps(rec) + "\n")
            mem = f"{rec['peak_mem_gb']:.2f}GB" if rec["peak_mem_gb"] is not None else "n/a"
            print(
                f"steps={steps} seed={seed} macroF1={rec['val_macro_f1']:.4f} "
                f"acc={rec['val_accuracy']:.4f} total={rec['total_s']:.1f}s "
                f"(train {rec['train_s']:.1f}s, eval {rec['eval_s']:.1f}s) peak={mem}"
            )

    summary = summarize(records, cfg["pilot"]["search_budget_hours"])
    summary_path = out.with_name("summary.json")
    summary_path.write_text(json.dumps({"config": cfg, "settings": summary}, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"records -> {out}\nsummary -> {summary_path}")


if __name__ == "__main__":
    main()

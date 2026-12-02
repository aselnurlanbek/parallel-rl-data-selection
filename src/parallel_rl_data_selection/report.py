"""Collect timing and quality results into ``reports/results.md`` and ``reports/results.json``.

Reads whatever exists: split manifest, embedding and clustering metadata, search run
summaries, replay reports and final test records. Missing pieces are reported as missing.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def mean_std(values: list[float], scale: float = 100.0) -> str:
    if not values:
        return "—"
    m = statistics.mean(values) * scale
    if len(values) == 1:
        return f"{m:.2f}"
    return f"{m:.2f} ± {statistics.stdev(values) * scale:.2f}"


def fmt_s(x: float | None) -> str:
    if x is None:
        return "—"
    if x >= 120:
        return f"{x / 60:.1f} min"
    return f"{x:.2f} s" if x < 10 else f"{x:.1f} s"


def table(header: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def method_label(s: dict[str, Any]) -> str:
    """Method name with the subset construction, e.g. ``rl (weights)``."""
    if s["method"] != "rl":
        return s["method"]
    return f"rl ({s.get('construction') or 'quota'})"


def collect(cfg: dict) -> dict[str, Any]:
    search_dir = Path(cfg["search"]["output_dir"])
    searches = []
    for d in sorted(search_dir.glob("*")):
        s = read_json(d / "summary.json")
        if not s:
            continue
        trials = [json.loads(l) for l in (d / "trials.jsonl").read_text().splitlines()]
        updates = [json.loads(l) for l in (d / "updates.jsonl").read_text().splitlines()]
        idle = [
            v for u in updates if u.get("batch_stats") for v in u["batch_stats"]["worker_idle_s"]
        ]
        searches.append(
            {
                "run": d.name,
                **{k: s.get(k) for k in (
                    "method", "seed", "evaluator", "runner", "num_workers", "gpus_per_worker",
                    "trials", "search_wall_s", "best_reward", "final_policy_entropy",
                    "evaluator_startup_s", "subset_size", "train_steps", "examples_per_cluster",
                    "construction", "weight_sigma", "initial_policy_entropy",
                    "final_kl_from_prior", "noisy_cluster_mass",
                )},
                "machines": len({w.get("host") for w in s.get("worker_info") or [{}]}),
                "trial_s_mean": statistics.mean(t["total_s"] for t in trials),
                "worker_idle_s_total": sum(idle) if idle else None,
                "policy_entropy_max": updates[-1]["policy_entropy_max"] if updates else None,
            }
        )

    speedups = []
    by_key = defaultdict(list)
    for s in searches:
        if s["evaluator"] == "ray":
            by_key[(method_label(s), s["seed"], s["runner"])].append(s)
    for (method, seed, runner), runs in sorted(by_key.items()):
        # Baseline: the one-worker run (the first by name if there are several). Every
        # multi-worker run of the same method and seed is compared with it, so a shared-GPU
        # run and a one-GPU-per-worker run each get a row.
        base = next((r for r in runs if r["num_workers"] == 1), None)
        if base is None:
            continue
        for r in sorted(runs, key=lambda r: (r["num_workers"], r["run"])):
            if r["num_workers"] > 1:
                speedups.append(
                    {
                        "method": method,
                        "seed": seed,
                        "runner": runner,
                        "workers": r["num_workers"],
                        "gpus_per_worker": r["gpus_per_worker"],
                        "machines": r["machines"],
                        "wall_1": base["search_wall_s"],
                        "wall_n": r["search_wall_s"],
                        "speedup": base["search_wall_s"] / r["search_wall_s"],
                        "trials_equal": base["trials"] == r["trials"],
                    }
                )

    replays = []
    for path in sorted(Path(cfg["replay"]["output_dir"]).glob("*/report.json")):
        rep = read_json(path)
        replays.append({"name": path.parent.name, **{k: rep[k] for k in (
            "runner", "gpus_per_worker", "num_candidates", "batch_size", "tolerance", "checks", "runs",
        )}})

    final_path = Path(cfg["final"]["output_dir"]) / "records.jsonl"
    finals = defaultdict(list)
    if final_path.exists():
        for rec in map(json.loads, final_path.read_text().splitlines()):
            finals[rec["source"]].append(rec)

    return {
        "splits": read_json(Path(cfg["data"]["dir"]) / "manifest.json"),
        "embed": read_json(Path(cfg["embed"]["dir"]) / "meta.json"),
        "cluster": read_json(Path(cfg["cluster"]["dir"]) / "meta.json"),
        "searches": searches,
        "speedups": speedups,
        "replays": replays,
        "final": {
            src: {
                "kind": recs[0]["kind"],
                "n_seeds": len(recs),
                "subset_size": recs[0]["subset_size"],
                "test_accuracy": [r["test_accuracy"] for r in recs],
                "test_macro_f1": [r["test_macro_f1"] for r in recs],
                "val_macro_f1": [r["val_macro_f1"] for r in recs],
                "search_val_macro_f1": recs[0].get("search_val_macro_f1"),
                "train_steps": recs[0]["train_steps"],
                "train_s_mean": statistics.mean(r["train_s"] for r in recs),
                "test_n": recs[0].get("test_n"),
            }
            for src, recs in sorted(finals.items())
        },
    }


def render(res: dict[str, Any], config_path: str) -> str:
    out = [
        "# Results",
        "",
        f"Generated by `python -m parallel_rl_data_selection.report --config {config_path}`. "
        f"Experiment settings: [`{config_path}`](../{config_path}).",
        "",
        "## Preprocessing",
        "",
    ]
    rows = []
    if res["splits"]:
        sp = res["splits"]["splits"]
        rows.append(["Splits", f"pool {sp['pool']['n']:,} / val {sp['val']['n']:,} / test {sp['test']['n']:,}", "—", "—"])
        if "labels_flipped" in sp["pool"]:
            flipped = sp["pool"]["labels_flipped"]
            where = ""
            if res["splits"].get("noisy_clusters"):
                where = f", all in {len(res['splits']['noisy_clusters'])} of the clusters"
            rows.append(["Label noise", f"{flipped:,} pool labels flipped ({flipped / sp['pool']['n']:.0%}){where}; val and test clean", "—", "—"])
    if res["embed"]:
        e = res["embed"]
        rows.append(["Embedding", e["model"], e["device"], fmt_s(e["encode_s"])])
    if res["cluster"]:
        c = res["cluster"]
        rows.append(["Clustering", f"k={c['k']}, sizes {min(c['sizes']):,}–{max(c['sizes']):,}", c["device"], fmt_s(c["fit_s"])])
    out += [table(["Step", "Detail", "Device", "Time"], rows) if rows else "_Missing._", ""]

    out += ["## Search runs", ""]
    if res["searches"]:
        rows = []
        for s in res["searches"]:
            ent = "—"
            if s["method"] == "rl" and s["policy_entropy_max"]:
                start = s.get("initial_policy_entropy") or s["policy_entropy_max"]
                ent = f"{start:.2f} → {s['final_policy_entropy']:.2f}"
            noisy = "—"
            if s.get("noisy_cluster_mass"):
                m = s["noisy_cluster_mass"]
                noisy = f"{m['initial']:.0%} → {m['final']:.0%}"
            evaluator = s["evaluator"] or "serial"
            if evaluator == "ray":
                evaluator += f" ×{s['num_workers']}"
                if s["gpus_per_worker"] is not None and s["gpus_per_worker"] < 1:
                    evaluator += f" ({s['gpus_per_worker']:g} GPU each)"
                if s["machines"] > 1:
                    evaluator += f" on {s['machines']} machines"
            if s["runner"] == "synthetic":
                evaluator += ", synthetic"
            rows.append([
                s["run"], method_label(s), evaluator, s["trials"], fmt_s(s["search_wall_s"]),
                fmt_s(s["trial_s_mean"]), f"{s['best_reward'] * 100:.2f}", ent, noisy,
            ])
        headers = ["Run", "Method", "Evaluator", "Trials", "Search wall", "Mean trial",
                   "Best val macro-F1", "Policy entropy (start → end)", "Policy weight on noisy clusters"]
        if all(r[-1] == "—" for r in rows):
            headers, rows = headers[:-1], [r[:-1] for r in rows]
        out += [table(headers, rows), ""]
    else:
        out += ["_No search runs yet._", ""]

    out += ["## Search speedup (Ray 1 worker → N workers)", ""]
    if res["speedups"]:
        rows = []
        for sp in res["speedups"]:
            label = f"{sp['workers']}" + (
                f" ({sp['gpus_per_worker']:g} GPU each, contention)" if sp["gpus_per_worker"] and sp["gpus_per_worker"] < 1 else ""
            ) + (f" (on {sp['machines']} machines)" if sp.get("machines", 1) > 1 else "")
            rows.append([sp["method"], sp["seed"], sp["runner"] or "trial", label, fmt_s(sp["wall_1"]),
                         fmt_s(sp["wall_n"]), f"{sp['speedup']:.2f}×", "yes" if sp["trials_equal"] else "NO"])
        out += [table(["Method", "Seed", "Runner", "Workers", "1-worker wall", "N-worker wall", "Speedup", "Same trials"], rows), ""]
    else:
        out += ["_Needs Ray search runs with 1 and N workers for the same method and seed._", ""]

    out += ["## Replay of fixed candidates", ""]
    if res["replays"]:
        for rep in res["replays"]:
            note = []
            if rep["runner"] == "synthetic":
                note.append("synthetic runner (no model)")
            if rep["gpus_per_worker"] is not None and rep["gpus_per_worker"] < 1:
                note.append(f"{rep['gpus_per_worker']:g} GPU per worker")
            out.append(
                f"**{rep['name']}**: {rep['num_candidates']} candidates, batches of {rep['batch_size']}, "
                f"tolerance {rep['tolerance'] * 100:.1f} macro-F1 points"
                + (f" ({'; '.join(note)})" if note else "") + "."
            )
            out.append("")
            rows = []
            for n, r in sorted(rep["runs"].items(), key=lambda kv: int(kv[0])):
                diff = r["max_abs_reward_diff"]
                rows.append([n, r["trials"], fmt_s(r["eval_wall_s"]), f"{r['speedup_vs_reference']:.2f}×",
                             "—" if diff is None else f"{diff * 100:.2f}", "yes" if r["within_tolerance"] else "NO",
                             f"{r['overlap']['overlap_fraction'] * 100:.0f}%", fmt_s(r["worker_idle_s_total"]), fmt_s(r["startup_s"])])
            out += [table(["Workers", "Trials", "Eval wall", "Speedup", "Max reward diff (pts)", "Within tol.", "Overlap", "Worker idle", "Startup"], rows), ""]
            checks = rep["checks"]
            out += ["Checks: " + ", ".join(f"{k} = {v}" for k, v in checks.items()), ""]
    else:
        out += ["_No replay reports yet._", ""]

    out += ["## Final test results", ""]
    if res["final"]:
        rows = []
        for src, f in res["final"].items():
            search_val = "—" if f["search_val_macro_f1"] is None else f"{f['search_val_macro_f1'] * 100:.2f}"
            rows.append([src, f["kind"], f"{f['subset_size']:,}", f["n_seeds"], mean_std(f["test_accuracy"]),
                         mean_std(f["test_macro_f1"]), search_val, f["train_steps"], fmt_s(f["train_s_mean"])])
        out += [table(["Source", "Kind", "Examples", "Seeds", "Test accuracy (%)", "Test macro-F1 (%)",
                       "Search val macro-F1", "Train steps", "Train time"], rows), ""]
        seeds = [f["n_seeds"] for f in res["final"].values() if f["kind"] != "full"]
        if seeds and min(seeds) < 3:
            out += ["Fewer than three seeds per subset: treat these as pilot results; quality preservation is not confirmed.", ""]
        test_n = next(iter(res["final"].values()))["test_n"]
        if res["splits"] and test_n and test_n < res["splits"]["splits"]["test"]["n"]:
            out += [f"Test scores use a {test_n:,}-example sample of the test split, not the full split.", ""]
    else:
        out += ["_No final records yet._", ""]
    return "\n".join(out)


def main() -> None:
    from .config import load_config

    p = argparse.ArgumentParser(description="Write reports/results.md from experiment outputs.")
    p.add_argument("--config", default="configs/search.yaml")
    p.add_argument("--out", default="reports")
    p.add_argument("overrides", nargs="*")
    args = p.parse_args()
    cfg = load_config(args.config, args.overrides)
    res = collect(cfg)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=2))
    (out / "results.md").write_text(render(res, args.config))
    print((out / "results.md").read_text())


if __name__ == "__main__":
    main()

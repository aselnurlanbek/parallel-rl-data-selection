import json

from parallel_rl_data_selection.final import (
    build_sources,
    discover_search_runs,
    final_steps,
    load_done,
)
from parallel_rl_data_selection.report import collect, render


def test_final_steps():
    assert final_steps(5750, 3, 16) == 1079
    assert final_steps(10, 0.01, 16) == 1


def write_run(d, name, reward, method="rl"):
    run = d / name
    run.mkdir(parents=True)
    (run / "winner.json").write_text(json.dumps({"reward": reward, "example_ids": ["a", "b"]}))
    (run / "summary.json").write_text(json.dumps({"method": method, "evaluator": "serial", "num_workers": 1}))
    return run


def test_discover_skips_synthetic_and_incomplete(tmp_path):
    write_run(tmp_path, "rl_seed0_serial", 0.8)
    write_run(tmp_path, "rl_seed0_ray2_synthetic", 0.5)
    (tmp_path / "random_seed0_serial").mkdir()  # no winner yet
    assert [p.name for p in discover_search_runs(tmp_path)] == ["rl_seed0_serial"]


def test_sources_are_deterministic_and_size_matched(tmp_path):
    runs = [write_run(tmp_path, "rl_seed0_serial", 0.8)]
    pool = [f"train-{i}" for i in range(100)]
    cfg = {"seed": 0}
    a = build_sources(cfg, runs, pool, 20, skip_full=False)
    b = build_sources(cfg, runs, pool, 20, skip_full=False)
    assert [s["source"] for s in a] == ["rl_seed0_serial", "random_single", "full"]
    assert a[1]["example_ids"] == b[1]["example_ids"]
    assert len(a[1]["example_ids"]) == len(set(a[1]["example_ids"])) == 20
    assert a[2]["example_ids"] == pool
    assert a[0]["search_val_macro_f1"] == 0.8 and a[0]["method"] == "rl"
    assert [s["source"] for s in build_sources(cfg, runs, pool, 20, skip_full=True)][-1] == "random_single"


def test_load_done(tmp_path):
    path = tmp_path / "records.jsonl"
    assert load_done(path) == set()
    path.write_text(json.dumps({"source": "full", "final_seed": 0}) + "\n")
    assert load_done(path) == {("full", 0)}


def test_report_handles_missing_outputs(tmp_path):
    cfg = {
        name: {"dir": str(tmp_path / name)} for name in ("data", "embed", "cluster")
    } | {
        "search": {"output_dir": str(tmp_path / "search")},
        "replay": {"output_dir": str(tmp_path / "replay")},
        "final": {"output_dir": str(tmp_path / "final")},
    }
    md = render(collect(cfg), "configs/x.yaml")
    assert "_No search runs yet._" in md and "_No final records yet._" in md


def test_policy_subset_becomes_its_own_source(tmp_path):
    run = write_run(tmp_path, "rl-weights_seed0_serial", 0.8)
    (run / "policy_subset.json").write_text(json.dumps({"example_ids": ["c", "d"]}))
    sources = build_sources({"seed": 0}, [run], [f"train-{i}" for i in range(100)], 20, True)
    assert [(s["source"], s["kind"]) for s in sources] == [
        ("rl-weights_seed0_serial", "search_winner"),
        ("rl-weights_seed0_serial_policy", "policy_mean"),
        ("random_single", "random_single"),
    ]
    assert sources[1]["example_ids"] == ["c", "d"]

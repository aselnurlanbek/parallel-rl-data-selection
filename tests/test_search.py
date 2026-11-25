"""Search loop checks with a fake evaluator (no model training)."""

import json

import numpy as np
import pytest

from parallel_rl_data_selection.search import run_search, trial_seed

K, PER = 8, 25
GOOD = {0, 1}


def members():
    return {c: [f"c{c}-{i:03d}" for i in range(PER)] for c in range(K)}


class FakeEvaluator:
    """Reward = share of the subset drawn from GOOD clusters, plus seeded noise."""

    num_workers = 1

    def __init__(self, noise=0.02):
        self.noise = noise
        self.calls = []

    def evaluate(self, tasks):
        out = []
        for t in tasks:
            self.calls.append(t)
            good = np.mean([int(i[1:].split("-")[0]) in GOOD for i in t.example_ids])
            noise = np.random.default_rng(t.seed).normal(scale=self.noise)
            out.append({"val_macro_f1": float(good + noise), "seed": t.seed, "total_s": 0.0})
        return out


def cfg(updates=60, batch=4):
    return {
        "seed": 7,
        "search": {
            "train_steps": 5,
            "batch_size": batch,
            "num_updates": updates,
            "policy_lr": 0.2,
            "normalize_advantage": True,
            "entropy_coef": 0.0,
            "reference_score": 0.25,
        },
    }


def test_rl_policy_learns_good_clusters(tmp_path):
    summary = run_search(cfg(), "rl", FakeEvaluator(), members(), tmp_path, subset_size=50)
    probs = np.array(summary["final_policy_probs"])
    assert probs[list(GOOD)].sum() > 0.8  # started at 2/8 = 0.25
    assert summary["final_policy_entropy"] < np.log(K) - 0.5
    updates = [json.loads(l) for l in (tmp_path / "updates.jsonl").read_text().splitlines()]
    assert np.mean([u["reward_mean"] for u in updates[-10:]]) > np.mean(
        [u["reward_mean"] for u in updates[:10]]
    )


def test_budget_and_seed_parity_between_methods(tmp_path):
    runs = {}
    for method in ("rl", "random"):
        ev = FakeEvaluator()
        summary = run_search(cfg(updates=5, batch=3), method, ev, members(), tmp_path / method, 50)
        runs[method] = (summary, ev)
    (rl, rl_ev), (rnd, rnd_ev) = runs["rl"], runs["random"]
    assert rl["trials"] == rnd["trials"] == len(rl_ev.calls) == len(rnd_ev.calls) == 15
    assert [t.seed for t in rl_ev.calls] == [t.seed for t in rnd_ev.calls]
    assert [t.seed for t in rl_ev.calls] == [trial_seed(7, i) for i in range(15)]
    for ev in (rl_ev, rnd_ev):
        assert all(len(t.example_ids) == len(set(t.example_ids)) == 50 for t in ev.calls)
        assert all(t.train_steps == 5 for t in ev.calls)


def test_outputs_are_written(tmp_path):
    run_search(cfg(updates=3, batch=2), "rl", FakeEvaluator(), members(), tmp_path, 50)
    trials = [json.loads(l) for l in (tmp_path / "trials.jsonl").read_text().splitlines()]
    assert len(trials) == 6
    assert len(list((tmp_path / "candidates").glob("*.json"))) == 6
    for t in trials:
        assert t["clusters"] and len(t["step_log_probs"]) == len(t["clusters"])
        assert t["reward_minus_ref"] == pytest.approx(t["reward"] - 0.25)
        ids = json.loads((tmp_path / "candidates" / f"{t['index']:05d}.json").read_text())
        assert len(ids) == 50
    winner = json.loads((tmp_path / "winner.json").read_text())
    assert winner["reward"] == max(t["reward"] for t in trials)
    assert len(winner["example_ids"]) == 50


def test_quota_mode_uses_many_clusters(tmp_path):
    c = cfg(updates=2, batch=2)
    c["search"]["examples_per_cluster"] = 10
    run_search(c, "rl", FakeEvaluator(), members(), tmp_path, subset_size=50)
    trials = [json.loads(l) for l in (tmp_path / "trials.jsonl").read_text().splitlines()]
    assert all(len(t["clusters"]) == 5 for t in trials)


def test_batch_size_one_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        run_search(cfg(batch=1), "rl", FakeEvaluator(), members(), tmp_path, 50)


def test_search_seed_overrides_top_level_seed(tmp_path):
    from parallel_rl_data_selection.search import search_seed

    assert search_seed({"seed": 0, "search": {}}) == 0
    assert search_seed({"seed": 0, "search": {"seed": None}}) == 0
    c = cfg(updates=1, batch=2)
    c["search"]["seed"] = 3
    ev = FakeEvaluator()
    run_search(c, "random", ev, members(), tmp_path, 50)
    assert [t.seed for t in ev.calls] == [trial_seed(3, 0), trial_seed(3, 1)]

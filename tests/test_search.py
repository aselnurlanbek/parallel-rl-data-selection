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


def weights_cfg(updates=60, batch=4):
    c = cfg(updates, batch)
    c["search"].update(construction="weights", weight_sigma=0.7)
    return c


def test_weights_policy_starts_at_random_and_learns_good_clusters(tmp_path):
    summary = run_search(
        weights_cfg(), "rl", FakeEvaluator(), members(), tmp_path, subset_size=50
    )
    assert sum(summary["initial_policy_probs"][c] for c in GOOD) == pytest.approx(0.25)
    assert sum(summary["final_policy_probs"][c] for c in GOOD) > 0.5
    assert summary["final_kl_from_prior"] > 0.1
    trials = [json.loads(l) for l in (tmp_path / "trials.jsonl").read_text().splitlines()]
    for t in trials:
        assert sum(t["cluster_counts"]) == 50 and t["clusters"] is None
    # Every cluster appears in the first batch: no cluster is left out by construction.
    assert all(n > 0 for t in trials[:4] for n in t["cluster_counts"])
    policy_subset = json.loads((tmp_path / "policy_subset.json").read_text())
    assert len(set(policy_subset["example_ids"])) == 50


def test_weights_and_random_share_budget_and_trial_seeds(tmp_path):
    ev_rl, ev_rand = FakeEvaluator(), FakeEvaluator()
    run_search(weights_cfg(3), "rl", ev_rl, members(), tmp_path / "rl", subset_size=50)
    run_search(weights_cfg(3), "random", ev_rand, members(), tmp_path / "random", subset_size=50)
    assert [t.seed for t in ev_rl.calls] == [t.seed for t in ev_rand.calls]
    assert {len(t.example_ids) for t in ev_rl.calls + ev_rand.calls} == {50}
    assert not (tmp_path / "random" / "policy_subset.json").exists()


def test_run_name_separates_constructions():
    from parallel_rl_data_selection.search import run_name

    assert run_name(weights_cfg(), "rl") == "rl-weights"
    assert run_name(cfg(), "rl") == "rl"
    assert run_name(weights_cfg(), "random") == "random"
    bad = cfg()
    bad["search"]["construction"] = "nope"
    with pytest.raises(ValueError):
        run_name(bad, "rl")

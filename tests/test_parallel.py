"""Ray evaluator checks with the model-free SyntheticRunner (CPU only)."""

import json

import pytest
import ray

from parallel_rl_data_selection.parallel import RayEvaluator, SyntheticRunner, overlap_stats
from parallel_rl_data_selection.replay import compare
from parallel_rl_data_selection.search import Task, run_search

TRIAL_S = 0.4
CFG = {"synthetic": {"trial_s": TRIAL_S}}


@pytest.fixture(scope="module", autouse=True)
def ray_cluster():
    ray.init(num_cpus=4, num_gpus=0, include_dashboard=False, configure_logging=False)
    yield
    ray.shutdown()


def tasks(n=4):
    return [Task([f"c0-{i:03d}", f"c1-{i:03d}"], train_steps=3, seed=100 + i) for i in range(n)]


def evaluate(num_workers, ts):
    ev = RayEvaluator(CFG, num_workers, gpus_per_worker=0, cpus_per_worker=1, runner_kind="synthetic")
    try:
        return ev.evaluate(ts), ev.last_batch_stats, ev
    finally:
        ev.shutdown()


def test_results_keep_task_order_and_match_direct_run():
    ts = tasks(5)
    results, _, _ = evaluate(2, ts)
    direct = SyntheticRunner({"synthetic": {"trial_s": 0}})
    for t, r in zip(ts, results):
        assert r["seed"] == t.seed
        assert r["val_macro_f1"] == direct.run(t.example_ids, 3, t.seed)["val_macro_f1"]
    assert {r["worker_id"] for r in results} == {0, 1}


def test_two_workers_overlap_and_halve_wall_time():
    ts = tasks(4)
    _, one, _ = evaluate(1, ts)
    _, two, _ = evaluate(2, ts)
    assert one["overlap"]["overlap_s"] == pytest.approx(0, abs=1e-3)
    assert two["overlap"]["overlap_fraction"] > 0.8
    assert one["batch_wall_s"] / two["batch_wall_s"] > 1.6
    assert len(two["worker_busy_s"]) == 2
    assert all(b == pytest.approx(2 * TRIAL_S, abs=0.15) for b in two["worker_busy_s"])


def test_refuses_more_gpus_than_available():
    with pytest.raises(RuntimeError, match="GPU"):
        RayEvaluator(CFG, 2, gpus_per_worker=1, cpus_per_worker=1, runner_kind="synthetic")


def test_search_loop_runs_on_ray_and_logs_batch_stats(tmp_path):
    members = {c: [f"c{c}-{i:03d}" for i in range(20)] for c in range(4)}
    cfg = {
        **CFG,
        "seed": 0,
        "search": {
            "train_steps": 3,
            "batch_size": 2,
            "num_updates": 2,
            "policy_lr": 0.1,
            "normalize_advantage": True,
            "entropy_coef": 0.0,
            "examples_per_cluster": 5,
        },
    }
    ev = RayEvaluator(cfg, 2, gpus_per_worker=0, cpus_per_worker=1, runner_kind="synthetic")
    try:
        summary = run_search(cfg, "rl", ev, members, tmp_path, subset_size=10)
    finally:
        ev.shutdown()
    assert summary["trials"] == 4 and summary["num_workers"] == 2
    updates = [json.loads(l) for l in (tmp_path / "updates.jsonl").read_text().splitlines()]
    assert all(u["batch_stats"]["overlap"]["overlap_s"] > 0 for u in updates)


def test_overlap_stats_sweep():
    recs = [
        {"started_at": 0.0, "ended_at": 2.0},
        {"started_at": 1.0, "ended_at": 3.0},
        {"started_at": 5.0, "ended_at": 6.0},
    ]
    s = overlap_stats(recs)
    assert s["overlap_s"] == pytest.approx(1.0)
    assert s["span_s"] == pytest.approx(6.0)
    assert s["busy_s"] == pytest.approx(5.0)


def fake_run(rewards, wall, start=0.0):
    recs = [
        {
            "index": i,
            "val_macro_f1": r,
            "total_s": 1.0,
            "dispatch_s": 0.01,
            "started_at": start + i,
            "ended_at": start + i + 1.5,
        }
        for i, r in enumerate(rewards)
    ]
    return {
        "records": recs,
        "wall_s": wall,
        "startup_s": 1.0,
        "worker_info": [{"gpu_ids": []}],
        "batches": [{"worker_idle_s": [0.1], "overlap": {"overlap_fraction": 0.5}}],
    }


def test_compare_flags_tolerance_and_speedup():
    ok = compare({1: fake_run([0.80, 0.70], 10.0), 2: fake_run([0.803, 0.698], 5.0)}, 0.005)
    assert ok["checks"]["rewards_within_tolerance"] and ok["checks"]["same_trials"]
    assert ok["runs"][2]["speedup_vs_reference"] == pytest.approx(2.0)
    assert ok["runs"][2]["max_abs_reward_diff"] == pytest.approx(0.003)
    bad = compare({1: fake_run([0.80, 0.70], 10.0), 2: fake_run([0.81, 0.70], 5.0)}, 0.005)
    assert not bad["checks"]["rewards_within_tolerance"]


def test_address_joins_a_cluster_and_spreads_workers_over_nodes():
    """Two one-CPU nodes on this machine stand in for two PCs; each gets one worker."""
    from ray.cluster_utils import Cluster

    ray.shutdown()
    cluster = Cluster(initialize_head=True, head_node_args={"num_cpus": 1, "num_gpus": 0})
    cluster.add_node(num_cpus=1, num_gpus=0)
    try:
        ev = RayEvaluator(
            CFG, 2, gpus_per_worker=0, cpus_per_worker=1, runner_kind="synthetic",
            address=cluster.address,
        )
        results = ev.evaluate(tasks(4))
        assert ev.num_nodes == 2
        assert {r["worker_id"] for r in results} == {0, 1}
        assert ev.last_batch_stats["overlap"]["overlap_fraction"] > 0.5
        ev.shutdown()
    finally:
        ray.shutdown()
        cluster.shutdown()
        ray.init(num_cpus=4, num_gpus=0, include_dashboard=False, configure_logging=False)

import itertools
import math
from collections import Counter

import numpy as np
import pytest
import torch

from parallel_rl_data_selection.policy import ClusterPolicy, build_subset


def make_members(sizes):
    return {c: [f"c{c}-{i:04d}" for i in range(n)] for c, n in enumerate(sizes)}


@pytest.mark.parametrize("seed", range(20))
def test_subset_has_exact_size_and_distinct_ids(seed):
    rng = np.random.default_rng(seed)
    sizes = rng.integers(1, 60, size=12).tolist()
    members = make_members(sizes)
    subset_size = int(rng.integers(1, sum(sizes) + 1))
    policy = ClusterPolicy(sizes)
    policy.logits.data = torch.randn(12, generator=torch.Generator().manual_seed(seed))
    choices, _ = policy.sample(subset_size, torch.Generator().manual_seed(seed))
    ids = build_subset(choices, members, subset_size, seed)
    assert len(ids) == len(set(ids)) == subset_size
    assert len(set(choices)) == len(choices)
    # Every chosen cluster except the last is included in full.
    for c in choices[:-1]:
        assert set(members[c]) <= set(ids)
    # Nothing comes from an unchosen cluster.
    allowed = set().union(*(members[c] for c in choices))
    assert set(ids) <= allowed


def test_partial_last_cluster_is_seeded():
    members = make_members([10, 10])
    a = build_subset([0, 1], members, 15, seed=1)
    b = build_subset([0, 1], members, 15, seed=1)
    c = build_subset([0, 1], members, 15, seed=2)
    assert a == b and a != c


def test_build_subset_rejects_wrong_boundary():
    members = make_members([10, 10, 10])
    with pytest.raises(ValueError):
        build_subset([0, 1, 2], members, 15, seed=0)  # cluster 2 is not needed


def test_log_prob_matches_sampling_frequencies():
    """Ordered draws without replacement: empirical frequency ~= exp(log_prob)."""
    sizes = [5, 5, 5, 5]
    policy = ClusterPolicy(sizes)
    policy.logits.data = torch.tensor([1.0, 0.0, -0.5, 0.7])
    gen = torch.Generator().manual_seed(0)
    n = 40_000
    counts = Counter(tuple(policy.sample(10, gen)[0]) for _ in range(n))
    total_p = 0.0
    for pair in itertools.permutations(range(4), 2):
        p = math.exp(float(policy.log_prob(list(pair))))
        total_p += p
        assert counts[pair] / n == pytest.approx(p, abs=0.01)
    assert total_p == pytest.approx(1.0, abs=1e-6)


def test_logged_step_log_probs_match_recomputed():
    policy = ClusterPolicy([3, 4, 5, 6, 7])
    policy.logits.data = torch.tensor([0.3, -1.0, 2.0, 0.0, 0.5])
    choices, step_lp = policy.sample(15, torch.Generator().manual_seed(4))
    assert sum(step_lp) == pytest.approx(float(policy.log_prob(choices)), abs=1e-6)


def test_empty_clusters_are_never_chosen():
    policy = ClusterPolicy([0, 5, 0, 5, 5])
    policy.logits.data = torch.tensor([10.0, 0.0, 10.0, 0.0, 0.0])
    gen = torch.Generator().manual_seed(0)
    for _ in range(200):
        choices, _ = policy.sample(10, gen)
        assert 0 not in choices and 2 not in choices
    with pytest.raises(ValueError):
        policy.log_prob([0])
    assert float(policy.entropy()) == pytest.approx(math.log(3))


def test_subset_larger_than_pool_is_rejected():
    with pytest.raises(ValueError):
        ClusterPolicy([2, 3]).sample(6, torch.Generator())


@pytest.mark.parametrize("seed", range(10))
def test_per_cluster_quota(seed):
    from parallel_rl_data_selection.policy import capacities

    rng = np.random.default_rng(seed)
    sizes = rng.integers(5, 200, size=10).tolist()
    members = make_members(sizes)
    quota = 30
    caps = capacities(members, quota)
    assert caps == [min(n, quota) for n in sizes]
    subset_size = int(rng.integers(1, sum(caps) + 1))
    policy = ClusterPolicy(caps)
    choices, _ = policy.sample(subset_size, torch.Generator().manual_seed(seed))
    ids = build_subset(choices, members, subset_size, seed, per_cluster=quota)
    assert len(ids) == len(set(ids)) == subset_size
    per = Counter(i.split("-")[0] for i in ids)
    for c in choices[:-1]:
        assert per[f"c{c}"] == caps[c]
    assert 0 < per[f"c{choices[-1]}"] <= caps[choices[-1]]
    assert set(per) == {f"c{c}" for c in choices}

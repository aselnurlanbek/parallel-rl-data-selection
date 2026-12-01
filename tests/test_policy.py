import itertools
import math
from collections import Counter

import numpy as np
import pytest
import torch

from parallel_rl_data_selection.policy import (
    ClusterPolicy,
    WeightPolicy,
    build_subset,
    build_weighted_subset,
)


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


# --- weights construction ---------------------------------------------------------------


def test_weight_policy_starts_as_uniform_sampling_of_the_pool():
    sizes = [100, 300, 0, 600]
    policy = WeightPolicy(sizes, sigma=0.5)
    assert policy.probs().tolist() == pytest.approx([0.1, 0.3, 0.0, 0.6])
    assert float(policy.kl_from_prior()) == pytest.approx(0.0, abs=1e-6)
    # Unperturbed weights give each cluster its pool share, on average.
    members = make_members(sizes)
    counts = np.mean(
        [build_weighted_subset(policy.logits.tolist(), members, 200, s)[1] for s in range(400)],
        axis=0,
    )
    assert counts == pytest.approx([20, 60, 0, 120], abs=1.5)


@pytest.mark.parametrize("seed", range(10))
def test_weighted_subset_has_exact_size_and_distinct_ids(seed):
    sizes = [40, 5, 0, 200, 60]
    members = make_members(sizes)
    z = WeightPolicy(sizes, sigma=2.0).sample(torch.Generator().manual_seed(seed))
    ids, counts = build_weighted_subset(z, members, 120, seed)
    assert len(ids) == len(set(ids)) == sum(counts) == 120
    assert all(n <= size for n, size in zip(counts, sizes))
    assert Counter(int(i[1:].split("-")[0]) for i in ids) == {
        c: n for c, n in enumerate(counts) if n
    }
    assert build_weighted_subset(z, members, 120, seed) == (ids, counts)


def test_weighted_subset_respects_cluster_capacity():
    members = make_members([10, 1000])
    # Nearly all weight on the 10-example cluster: it fills up and the rest spills over.
    ids, counts = build_weighted_subset([10.0, -10.0], members, 50, seed=0)
    assert counts == [10, 40]
    with pytest.raises(ValueError):
        build_weighted_subset([0.0, 0.0], members, 2000, seed=0)


def test_weight_policy_log_prob_gradient_points_at_the_sample():
    policy = WeightPolicy([10, 10, 0, 10], sigma=0.5)
    z = (policy.logits.detach() + torch.tensor([1.0, -1.0, 5.0, 0.0])).tolist()
    policy.log_prob(z).backward()
    # d/d mean of the Gaussian log density is (z - mean) / sigma^2; empty clusters get none.
    assert policy.logits.grad.tolist() == pytest.approx([4.0, -4.0, 0.0, 0.0])

"""Cluster-level subset policies and their REINFORCE update.

Two ways to turn a policy over clusters into a fixed-size subset:

``weights`` (:class:`WeightPolicy`, the default in ``configs/search.yaml``)
    The policy holds one log-weight per cluster, initialised to the cluster's share of the
    pool. A candidate perturbs the log-weights with Gaussian noise, and the subset draws
    examples from every cluster in proportion to the perturbed weights. The unperturbed
    starting policy is therefore uniform random sampling of the pool, and every subset
    covers all clusters.

``quota`` (:class:`ClusterPolicy`)
    The policy picks which clusters enter the subset, described below. It leaves about half
    of the clusters out of every subset, which skews labels on AG News.

The quota policy is a vector of state-independent logits, one per cluster. A candidate subset is
built by sampling clusters one at a time without replacement (Plackett-Luce): at each step
the softmax runs over the clusters that are still eligible (not chosen yet and non-empty),
so the logged log probabilities match the real sampling distribution. Each chosen cluster
contributes its capacity (all members, or a fixed per-cluster quota drawn at random) until
the next one would overshoot the fixed subset size; the last cluster contributes only the
remainder.

With AG News and k=32, whole clusters average ~3.6k examples against a ~5.75k subset, so
whole-cluster subsets would hold only one to three label-skewed clusters. A per-cluster quota
(``search.examples_per_cluster``) keeps roughly half of the clusters in every subset.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch


@dataclass
class Candidate:
    index: int
    seed: int
    example_ids: list[str]
    clusters: list[int] | None = None
    step_log_probs: list[float] = field(default_factory=list)
    log_weights: list[float] | None = None
    cluster_counts: list[int] | None = None

    @property
    def log_prob(self) -> float:
        return float(sum(self.step_log_probs))

    @property
    def action(self) -> list[int] | list[float] | None:
        """What the policy sampled: ordered clusters (quota) or log-weights (weights)."""
        return self.clusters if self.clusters is not None else self.log_weights


class ClusterPolicy(torch.nn.Module):
    def __init__(self, sizes: list[int] | np.ndarray) -> None:
        super().__init__()
        self.register_buffer("sizes", torch.as_tensor(np.asarray(sizes), dtype=torch.long))
        self.logits = torch.nn.Parameter(torch.zeros(len(sizes)))

    @property
    def k(self) -> int:
        return len(self.sizes)

    def _step_log_probs(self, choices: list[int]) -> torch.Tensor:
        eligible = self.sizes > 0
        out = []
        for c in choices:
            if not eligible[c]:
                raise ValueError(f"cluster {c} is not eligible at this step")
            logp = torch.log_softmax(self.logits.masked_fill(~eligible, -math.inf), dim=0)
            out.append(logp[c])
            eligible = eligible.clone()
            eligible[c] = False
        return torch.stack(out)

    def log_prob(self, choices: list[int]) -> torch.Tensor:
        """Differentiable log probability of an ordered cluster sequence."""
        return self._step_log_probs(choices).sum()

    @torch.no_grad()
    def sample(self, subset_size: int, gen: torch.Generator) -> tuple[list[int], list[float]]:
        """Sample clusters until their total size reaches ``subset_size``."""
        if subset_size > int(self.sizes.sum()):
            raise ValueError("subset_size exceeds the pool size")
        eligible = self.sizes > 0
        choices, total = [], 0
        while total < subset_size:
            probs = torch.softmax(self.logits.masked_fill(~eligible, -math.inf), dim=0)
            c = int(torch.multinomial(probs, 1, generator=gen))
            choices.append(c)
            eligible[c] = False
            total += int(self.sizes[c])
        return choices, self._step_log_probs(choices).tolist()

    def probs(self) -> torch.Tensor:
        return torch.softmax(self.logits.masked_fill(self.sizes == 0, -math.inf), dim=0)

    def entropy(self) -> torch.Tensor:
        """Entropy of the first-step distribution over non-empty clusters."""
        p = self.probs()
        nz = p > 0
        return -(p[nz] * p[nz].log()).sum()

    def bonus(self) -> torch.Tensor:
        """Regulariser added to the objective: entropy, to avoid early collapse."""
        return self.entropy()


class WeightPolicy(torch.nn.Module):
    """Gaussian policy over per-cluster log-weights.

    ``logits`` is the mean; a candidate samples ``z = logits + sigma * noise`` and its subset
    draws examples from each cluster in proportion to ``softmax(z)``. The mean starts at the
    log of each cluster's share of the pool, so the mean policy starts as uniform random
    sampling of the pool. ``sigma`` is fixed and sets how far candidates explore.
    """

    def __init__(self, sizes: list[int] | np.ndarray, sigma: float) -> None:
        super().__init__()
        if sigma <= 0:
            raise ValueError("sigma must be positive")
        sizes_t = torch.as_tensor(np.asarray(sizes), dtype=torch.long)
        if int(sizes_t.sum()) == 0:
            raise ValueError("the pool is empty")
        self.sigma = float(sigma)
        self.register_buffer("sizes", sizes_t)
        share = sizes_t.float() / sizes_t.sum()
        prior = torch.where(sizes_t > 0, share.clamp_min(1e-30).log(), torch.zeros_like(share))
        self.register_buffer("prior_log_probs", prior)
        self.logits = torch.nn.Parameter(prior.clone())

    @property
    def k(self) -> int:
        return len(self.sizes)

    @torch.no_grad()
    def sample(self, gen: torch.Generator) -> list[float]:
        """Sample perturbed log-weights (one per cluster)."""
        noise = torch.randn(self.k, generator=gen)
        return (self.logits + self.sigma * noise).tolist()

    def log_prob(self, log_weights: list[float]) -> torch.Tensor:
        """Differentiable Gaussian log density of sampled log-weights, up to a constant."""
        z = torch.as_tensor(log_weights, dtype=self.logits.dtype)
        live = self.sizes > 0
        return -((z - self.logits)[live] ** 2).sum() / (2 * self.sigma**2)

    def probs(self) -> torch.Tensor:
        """Sampling weights of the mean policy."""
        return torch.softmax(self.logits.masked_fill(self.sizes == 0, -math.inf), dim=0)

    def entropy(self) -> torch.Tensor:
        """Entropy of the mean policy's cluster weights."""
        p = self.probs()
        nz = p > 0
        return -(p[nz] * p[nz].log()).sum()

    def kl_from_prior(self) -> torch.Tensor:
        """KL(mean policy weights || pool shares); zero means uniform random sampling."""
        p = self.probs()
        nz = p > 0
        return (p[nz] * (p[nz].log() - self.prior_log_probs[nz])).sum()

    def bonus(self) -> torch.Tensor:
        """Regulariser added to the objective: stay close to uniform random sampling."""
        return -self.kl_from_prior()


def allocate_counts(
    probs: np.ndarray, sizes: np.ndarray, subset_size: int, rng: np.random.Generator
) -> np.ndarray:
    """Split ``subset_size`` draws over clusters in proportion to ``probs``.

    Counts are multinomial. A cluster cannot give more examples than it has, so any excess
    is redrawn among the clusters that still have room.
    """
    sizes = np.asarray(sizes, dtype=np.int64)
    if subset_size > sizes.sum():
        raise ValueError("subset_size exceeds the pool size")
    probs = np.asarray(probs, dtype=np.float64)
    counts = np.zeros(len(sizes), dtype=np.int64)
    remaining = subset_size
    while remaining:
        room = sizes - counts
        p = np.where(room > 0, probs, 0.0)
        # If every cluster with weight is full, fall back to the room that is left.
        p = p / p.sum() if p.sum() > 0 else room / room.sum()
        counts += rng.multinomial(remaining, p)
        over = np.maximum(counts - sizes, 0)
        counts -= over
        remaining = int(over.sum())
    return counts


def build_weighted_subset(
    log_weights: list[float] | np.ndarray,
    members: dict[int, list[str]],
    subset_size: int,
    seed: int,
) -> tuple[list[str], list[int]]:
    """Draw exactly ``subset_size`` examples, each cluster in proportion to its weight.

    Returns the example IDs and the number drawn from each cluster.
    """
    sizes = np.array([len(members[c]) for c in range(len(members))])
    z = np.asarray(log_weights, dtype=np.float64)
    z = np.where(sizes > 0, z, -np.inf)
    probs = np.exp(z - z[np.isfinite(z)].max())
    probs /= probs.sum()
    rng = np.random.default_rng(seed)
    counts = allocate_counts(probs, sizes, subset_size, rng)
    ids: list[str] = []
    for c, n in enumerate(counts):
        if n:
            pool = members[c]
            ids.extend(pool[i] for i in np.sort(rng.choice(len(pool), size=int(n), replace=False)))
    return ids, counts.tolist()


def capacities(members: dict[int, list[str]], per_cluster: int | None) -> list[int]:
    """Examples each cluster contributes when chosen: its size, capped at ``per_cluster``."""
    sizes = [len(members[c]) for c in range(len(members))]
    return sizes if per_cluster is None else [min(n, per_cluster) for n in sizes]


def build_subset(
    choices: list[int],
    members: dict[int, list[str]],
    subset_size: int,
    seed: int,
    per_cluster: int | None = None,
) -> list[str]:
    """Draw from the chosen clusters until exactly ``subset_size`` examples.

    Every chosen cluster except the last contributes its capacity (all members, or
    ``per_cluster`` random members); the last contributes only the remainder.
    """
    caps = capacities(members, per_cluster)
    rng = np.random.default_rng(seed)

    def draw(c: int, n: int) -> list[str]:
        pool = members[c]
        if n == len(pool):
            return list(pool)
        return [pool[i] for i in np.sort(rng.choice(len(pool), size=n, replace=False))]

    ids: list[str] = []
    for c in choices[:-1]:
        ids.extend(draw(c, caps[c]))
    remaining = subset_size - len(ids)
    if not 0 < remaining <= caps[choices[-1]]:
        raise ValueError("choices do not end exactly at the subset-size boundary")
    ids.extend(draw(choices[-1], remaining))
    return ids


def reinforce_update(
    policy: ClusterPolicy | WeightPolicy,
    optimizer: torch.optim.Optimizer,
    candidates: list[Candidate],
    rewards: list[float],
    normalize: bool = True,
    entropy_coef: float = 0.0,
) -> dict[str, float]:
    """One REINFORCE step with the batch-mean reward as baseline.

    ``entropy_coef`` scales the policy's regulariser (``policy.bonus()``).
    """
    r = torch.tensor(rewards, dtype=torch.float32)
    adv = r - r.mean()
    if normalize and len(r) > 1 and r.std() > 1e-8:
        adv = adv / r.std()
    log_probs = torch.stack([policy.log_prob(c.action) for c in candidates])
    entropy = policy.entropy()
    loss = -(adv * log_probs).mean() - entropy_coef * policy.bonus()
    optimizer.zero_grad()
    loss.backward()
    grad_norm = float(policy.logits.grad.norm())
    optimizer.step()
    return {
        "loss": float(loss),
        "grad_norm": grad_norm,
        "advantages": adv.tolist(),
        "entropy_before": float(entropy),
    }

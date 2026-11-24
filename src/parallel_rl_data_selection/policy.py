"""Cluster-level subset policy and its REINFORCE update.

The policy is a vector of state-independent logits, one per cluster. A candidate subset is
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

    @property
    def log_prob(self) -> float:
        return float(sum(self.step_log_probs))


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
    policy: ClusterPolicy,
    optimizer: torch.optim.Optimizer,
    candidates: list[Candidate],
    rewards: list[float],
    normalize: bool = True,
    entropy_coef: float = 0.0,
) -> dict[str, float]:
    """One REINFORCE step with the batch-mean reward as baseline."""
    r = torch.tensor(rewards, dtype=torch.float32)
    adv = r - r.mean()
    if normalize and len(r) > 1 and r.std() > 1e-8:
        adv = adv / r.std()
    log_probs = torch.stack([policy.log_prob(c.clusters) for c in candidates])
    entropy = policy.entropy()
    loss = -(adv * log_probs).mean() - entropy_coef * entropy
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

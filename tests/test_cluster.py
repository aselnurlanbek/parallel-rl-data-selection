import numpy as np
import torch

from parallel_rl_data_selection.cluster import assign, minibatch_kmeans


def blobs(k=5, per=400, dim=16, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(scale=10.0, size=(k, dim))
    x = np.concatenate([c + rng.normal(size=(per, dim)) for c in centers])
    y = np.repeat(np.arange(k), per)
    return torch.tensor(x, dtype=torch.float32), y


def test_recovers_separated_blobs():
    x, y = blobs()
    centers = minibatch_kmeans(x, k=5, batch_size=256, iters=100, seed=0)
    labels, _ = assign(x, centers)
    labels = labels.numpy()
    # Each true blob maps to exactly one cluster and vice versa.
    for blob in range(5):
        assert len(np.unique(labels[y == blob])) == 1
    assert len(np.unique(labels)) == 5


def test_deterministic_for_fixed_seed():
    x, _ = blobs()
    a = minibatch_kmeans(x, k=5, batch_size=128, iters=20, seed=3)
    b = minibatch_kmeans(x, k=5, batch_size=128, iters=20, seed=3)
    assert torch.equal(a, b)

import numpy as np
import pandas as pd
import pytest

from parallel_rl_data_selection.data import (
    build_splits,
    choose_noisy_clusters,
    stratified_val_indices,
)


def fake_frames(n_train=1000, n_test=200, seed=0):
    rng = np.random.default_rng(seed)
    labels = rng.choice(4, size=n_train, p=[0.4, 0.3, 0.2, 0.1])
    train = pd.DataFrame({"text": [f"train {i}" for i in range(n_train)], "label": labels})
    test = pd.DataFrame(
        {"text": [f"test {i}" for i in range(n_test)], "label": rng.integers(0, 4, n_test)}
    )
    return train, test


def test_splits_are_disjoint_and_cover_train():
    train, test = fake_frames()
    s = build_splits(train, test, val_size=150, seed=0)
    pool, val, tst = (set(s[k]["id"]) for k in ("pool", "val", "test"))
    assert not pool & val and not pool & tst and not val & tst
    assert pool | val == {f"train-{i}" for i in range(len(train))}
    assert tst == {f"test-{i}" for i in range(len(test))}
    assert len(val) == 150


def test_ids_point_to_original_rows():
    train, test = fake_frames()
    s = build_splits(train, test, val_size=150, seed=0)
    for name, raw in (("pool", train), ("val", train), ("test", test)):
        rows = s[name]["id"].str.split("-").str[1].astype(int)
        assert (raw.loc[rows, "text"].to_numpy() == s[name]["text"].to_numpy()).all()
        assert (raw.loc[rows, "label"].to_numpy() == s[name]["label"].to_numpy()).all()


def test_split_is_deterministic_and_seed_dependent():
    train, test = fake_frames()
    a = build_splits(train, test, val_size=150, seed=0)["val"]["id"].tolist()
    b = build_splits(train, test, val_size=150, seed=0)["val"]["id"].tolist()
    c = build_splits(train, test, val_size=150, seed=1)["val"]["id"].tolist()
    assert a == b
    assert a != c


def test_val_is_stratified():
    train, _ = fake_frames(n_train=10_000)
    labels = train["label"].to_numpy()
    idx = stratified_val_indices(labels, val_size=1000, seed=0)
    assert len(idx) == len(set(idx)) == 1000
    full = np.bincount(labels, minlength=4) / len(labels)
    val = np.bincount(labels[idx], minlength=4) / len(idx)
    assert np.abs(full - val).max() <= 1 / 1000 + 1e-9


@pytest.mark.parametrize("val_size", [0, 1000])
def test_val_size_bounds(val_size):
    with pytest.raises(ValueError):
        stratified_val_indices(np.zeros(1000), val_size=val_size, seed=0)


def test_pool_size_subsample_is_stratified_and_disjoint():
    train, test = fake_frames(n_train=4000)
    full = build_splits(train, test, val_size=400, seed=0)
    small = build_splits(train, test, val_size=400, seed=0, pool_size=1000)
    assert len(small["pool"]) == 1000
    assert small["val"]["id"].tolist() == full["val"]["id"].tolist()
    assert set(small["pool"]["id"]) <= set(full["pool"]["id"])
    full_p = full["pool"]["label"].value_counts(normalize=True).sort_index()
    small_p = small["pool"]["label"].value_counts(normalize=True).sort_index()
    assert (full_p - small_p).abs().max() <= 1 / 1000 + 1e-9


def test_label_noise_flips_exact_fraction_of_pool_only():
    train, test = fake_frames(n_train=4000)
    clean = build_splits(train, test, val_size=400, seed=0)
    noise = {"rate": 0.2, "seed": 0}
    noisy = build_splits(train, test, val_size=400, seed=0, label_noise=noise)
    again = build_splits(train, test, val_size=400, seed=0, label_noise=noise)
    pool = noisy["pool"]
    assert pool["id"].tolist() == clean["pool"]["id"].tolist()
    assert pool["clean_label"].tolist() == clean["pool"]["label"].tolist()
    flipped = pool["label"] != pool["clean_label"]
    assert flipped.sum() == round(0.2 * len(pool))
    assert set(pool["label"]) <= {0, 1, 2, 3}
    assert pool["label"].tolist() == again["pool"]["label"].tolist()
    for name in ("val", "test"):
        assert noisy[name].equals(clean[name])
    # Flips land on every other class, not just one.
    assert ((pool["label"] - pool["clean_label"]) % 4)[flipped].nunique() == 3


def test_structured_label_noise_stays_inside_the_noisy_clusters():
    train, test = fake_frames(n_train=4000)
    clean = build_splits(train, test, val_size=400, seed=0)
    ids = clean["pool"]["id"].tolist()
    cluster_of = {i: n % 8 for n, i in enumerate(ids)}
    noisy_clusters = choose_noisy_clusters(list(cluster_of.values()), 0.5, seed=0)
    assert len(noisy_clusters) == 4 and set(noisy_clusters) < set(range(8))
    assert noisy_clusters == choose_noisy_clusters(list(cluster_of.values()), 0.5, seed=0)
    noisy_ids = {i for i, c in cluster_of.items() if c in noisy_clusters}
    pool = build_splits(
        train, test, val_size=400, seed=0, label_noise={"rate": 0.4, "seed": 0}, noisy_ids=noisy_ids
    )["pool"]
    flipped = pool["label"] != pool["clean_label"]
    inside = pool["id"].isin(noisy_ids)
    assert flipped[~inside].sum() == 0
    assert flipped[inside].sum() == round(0.4 * inside.sum())

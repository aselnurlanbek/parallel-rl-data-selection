"""Deterministic AG News splits keyed by stable example IDs.

Splits:
  pool  - AG News train minus the validation split; the only data selection may draw from
  val   - stratified sample of AG News train, used for trial rewards and winner selection
  test  - official AG News test split, used only for final evaluation

Example IDs are ``train-<row>`` and ``test-<row>``, where ``<row>`` is the row index in the
original Hugging Face split, so they stay stable across machines and runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

SPLITS = ("pool", "val", "test")
LABEL_NAMES = ("World", "Sports", "Business", "Sci/Tech")


def stratified_val_indices(labels: np.ndarray, val_size: int, seed: int) -> np.ndarray:
    """Pick ``val_size`` row indices with label proportions matching ``labels``.

    Per-label quotas use largest-remainder rounding so they sum exactly to ``val_size``.
    """
    labels = np.asarray(labels)
    if not 0 < val_size < len(labels):
        raise ValueError(f"val_size must be in (0, {len(labels)}), got {val_size}")
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(labels, return_counts=True)
    exact = counts / counts.sum() * val_size
    quotas = np.floor(exact).astype(int)
    for i in np.argsort(-(exact - quotas), kind="stable")[: val_size - quotas.sum()]:
        quotas[i] += 1
    picked = []
    for cls, quota in zip(classes, quotas):
        rows = np.flatnonzero(labels == cls)
        picked.append(rng.choice(rows, size=quota, replace=False))
    return np.sort(np.concatenate(picked))


def ids_digest(ids: list[str] | pd.Series) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()[:16]


def choose_noisy_clusters(cluster_ids: list[int], fraction: float, seed: int) -> list[int]:
    """Pick ``round(fraction * n_clusters)`` clusters (at least one) to hold the label noise."""
    if not 0 < fraction <= 1:
        raise ValueError(f"cluster_fraction must be in (0, 1], got {fraction}")
    clusters = sorted(set(cluster_ids))
    n = max(1, round(fraction * len(clusters)))
    rng = np.random.default_rng([seed, 1])
    return sorted(int(c) for c in rng.choice(clusters, size=n, replace=False))


def add_label_noise(
    pool: pd.DataFrame, rate: float, seed: int, noisy_ids: set[str] | None = None
) -> pd.DataFrame:
    """Flip the labels of exactly ``round(rate * n)`` eligible rows to a different class.

    Every row is eligible unless ``noisy_ids`` is given; then only rows with those IDs are,
    and ``rate`` applies within them. The new class is uniform over the other classes. The
    original label is kept in ``clean_label``; ``label`` holds the noisy one that training
    sees.
    """
    if not 0 < rate < 1:
        raise ValueError(f"label noise rate must be in (0, 1), got {rate}")
    rng = np.random.default_rng(seed)
    clean = pool["label"].to_numpy()
    n_classes = len(LABEL_NAMES)
    eligible = np.arange(len(pool))
    if noisy_ids is not None:
        eligible = np.flatnonzero(pool["id"].isin(noisy_ids).to_numpy())
    rows = rng.choice(eligible, size=round(rate * len(eligible)), replace=False)
    noisy = clean.copy()
    noisy[rows] = (clean[rows] + rng.integers(1, n_classes, size=len(rows))) % n_classes
    return pool.assign(clean_label=clean, label=noisy)


def build_splits(
    train: pd.DataFrame,
    test: pd.DataFrame,
    val_size: int,
    seed: int,
    pool_size: int | None = None,
    label_noise: dict | None = None,
    noisy_ids: set[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Build pool/val/test frames with columns ``id, text, label`` from raw HF frames.

    ``pool_size`` optionally keeps a stratified subsample of the pool (for demos and
    reduced-compute runs); IDs still refer to the original rows. ``label_noise``
    (``{"rate": ..., "seed": ...}``) flips that fraction of pool labels, or of the pool rows
    in ``noisy_ids`` when given; validation and test stay clean, and the pool's membership
    and IDs do not change.
    """
    train = train.reset_index(drop=True).assign(id=lambda d: "train-" + d.index.astype(str))
    test = test.reset_index(drop=True).assign(id=lambda d: "test-" + d.index.astype(str))
    val_idx = stratified_val_indices(train["label"].to_numpy(), val_size, seed)
    is_val = np.zeros(len(train), dtype=bool)
    is_val[val_idx] = True
    cols = ["id", "text", "label"]
    pool = train.loc[~is_val, cols].reset_index(drop=True)
    if pool_size:
        keep = stratified_val_indices(pool["label"].to_numpy(), pool_size, seed + 1)
        pool = pool.iloc[keep].reset_index(drop=True)
    if label_noise:
        pool = add_label_noise(
            pool, label_noise["rate"], label_noise.get("seed", seed), noisy_ids
        )
    return {
        "pool": pool,
        "val": train.loc[is_val, cols].reset_index(drop=True),
        "test": test[cols].reset_index(drop=True),
    }


def prepare_splits(cfg: dict, force: bool = False) -> Path:
    """Download AG News, build splits and write them with a manifest. Idempotent."""
    out = Path(cfg["data"]["dir"])
    manifest_path = out / "manifest.json"
    if manifest_path.exists() and not force:
        manifest = json.loads(manifest_path.read_text())
        if (
            manifest["seed"] == cfg["seed"]
            and manifest["val_size"] == cfg["data"]["val_size"]
            and manifest.get("pool_size") == cfg["data"].get("pool_size")
            and manifest.get("label_noise") == cfg["data"].get("label_noise")
        ):
            return out
        raise RuntimeError(
            f"{manifest_path} was built with a different seed/val_size/pool_size/label_noise; "
            "pass --force to rebuild"
        )

    from datasets import load_dataset

    noise = cfg["data"].get("label_noise")
    noisy_clusters, noisy_ids = None, None
    if noise and noise.get("cluster_fraction"):
        # Structured noise: confined to a random set of clusters. Assignments depend only
        # on the text, so they come from the clean pool's clustering.
        path = Path(noise["cluster_dir"]) / "assignments.parquet"
        if not path.exists():
            raise RuntimeError(
                f"{path} not found: cluster the clean pool first "
                "(python -m parallel_rl_data_selection.cluster)"
            )
        assignments = pd.read_parquet(path)
        noisy_clusters = choose_noisy_clusters(
            assignments["cluster"].tolist(), noise["cluster_fraction"], noise.get("seed", cfg["seed"])
        )
        noisy_ids = set(assignments.loc[assignments["cluster"].isin(noisy_clusters), "id"])

    ds = load_dataset(cfg["data"]["dataset"])
    splits = build_splits(
        ds["train"].to_pandas(),
        ds["test"].to_pandas(),
        cfg["data"]["val_size"],
        cfg["seed"],
        pool_size=cfg["data"].get("pool_size"),
        label_noise=noise,
        noisy_ids=noisy_ids,
    )
    if noisy_ids is not None and not noisy_ids <= set(splits["pool"]["id"]):
        raise RuntimeError(f"{noise['cluster_dir']} was not built from this pool")
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "dataset": cfg["data"]["dataset"],
        "seed": cfg["seed"],
        "val_size": cfg["data"]["val_size"],
        "pool_size": cfg["data"].get("pool_size"),
        "label_noise": noise,
        "noisy_clusters": noisy_clusters,
        "label_names": list(LABEL_NAMES),
        "splits": {},
    }
    for name, frame in splits.items():
        frame.to_parquet(out / f"{name}.parquet", index=False)
        manifest["splits"][name] = {
            "n": len(frame),
            "label_counts": {int(k): int(v) for k, v in frame["label"].value_counts().sort_index().items()},
            "ids_sha256_16": ids_digest(frame["id"]),
        }
        if "clean_label" in frame:
            manifest["splits"][name]["labels_flipped"] = int(
                (frame["label"] != frame["clean_label"]).sum()
            )
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return out


def load_split(cfg: dict, name: str) -> pd.DataFrame:
    if name not in SPLITS:
        raise ValueError(f"Unknown split {name!r}; expected one of {SPLITS}")
    return pd.read_parquet(Path(cfg["data"]["dir"]) / f"{name}.parquet")


def main() -> None:
    from .config import load_config

    p = argparse.ArgumentParser(description="Build deterministic AG News splits.")
    p.add_argument("--config", default="configs/pilot.yaml")
    p.add_argument("--force", action="store_true")
    p.add_argument("overrides", nargs="*", help="dotted overrides, e.g. data.val_size=2000")
    args = p.parse_args()
    cfg = load_config(args.config, args.overrides)
    out = prepare_splits(cfg, force=args.force)
    print((out / "manifest.json").read_text())


if __name__ == "__main__":
    main()

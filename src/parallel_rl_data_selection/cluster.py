"""PyTorch mini-batch k-means over cached pool embeddings.

Initialization is k-means++ on a random sample; updates use per-center running means
(Sculley, 2010) computed batch-wise on the GPU. Outputs in ``cluster.dir``:
``assignments.parquet`` (id, cluster, distance), ``centroids.npy`` and ``meta.json``
(sizes, per-cluster label counts, inertia, timing).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import ids_digest, load_split, prepare_splits
from .embed import embed_pool, load_embeddings


def kmeans_pp(x: torch.Tensor, k: int, gen: torch.Generator) -> torch.Tensor:
    """k-means++ seeding on CPU tensor ``x``."""
    n = x.shape[0]
    centers = [x[torch.randint(n, (1,), generator=gen)].squeeze(0)]
    d2 = torch.cdist(x, centers[0][None]).squeeze(1) ** 2
    for _ in range(1, k):
        idx = torch.multinomial(d2 / d2.sum(), 1, generator=gen)
        centers.append(x[idx].squeeze(0))
        d2 = torch.minimum(d2, torch.cdist(x, centers[-1][None]).squeeze(1) ** 2)
    return torch.stack(centers)


@torch.no_grad()
def assign(x: torch.Tensor, centers: torch.Tensor, chunk: int = 65536) -> tuple[torch.Tensor, torch.Tensor]:
    labels, dists = [], []
    for start in range(0, x.shape[0], chunk):
        d = torch.cdist(x[start : start + chunk], centers)
        dist, lab = d.min(dim=1)
        labels.append(lab)
        dists.append(dist)
    return torch.cat(labels), torch.cat(dists)


@torch.no_grad()
def minibatch_kmeans(
    x: torch.Tensor,
    k: int,
    batch_size: int,
    iters: int,
    seed: int,
    init_sample: int = 20000,
) -> torch.Tensor:
    """Return ``k`` centers for ``x`` (any device). Deterministic for a fixed seed and device."""
    n = x.shape[0]
    gen = torch.Generator().manual_seed(seed)
    sample = torch.randperm(n, generator=gen)[: min(init_sample, n)]
    centers = kmeans_pp(x[sample.to(x.device)].float().cpu(), k, gen).to(x.device)
    counts = torch.zeros(k, device=x.device)
    for _ in range(iters):
        idx = torch.randint(n, (min(batch_size, n),), generator=gen).to(x.device)
        batch = x[idx]
        lab = torch.cdist(batch, centers).argmin(dim=1)
        n_b = torch.bincount(lab, minlength=k).float()
        sums = torch.zeros_like(centers).index_add_(0, lab, batch)
        counts += n_b
        hit = n_b > 0
        centers[hit] += (sums[hit] - n_b[hit, None] * centers[hit]) / counts[hit, None]
    return centers


def cluster_pool(cfg: dict, force: bool = False) -> Path:
    ccfg = cfg["cluster"]
    out = Path(ccfg["dir"])
    meta_path = out / "meta.json"
    ids, emb = load_embeddings(cfg)
    digest = ids_digest(ids)
    key = {"k": ccfg["k"], "seed": cfg["seed"], "ids_sha256_16": digest}
    if meta_path.exists() and not force:
        meta = json.loads(meta_path.read_text())
        if all(meta.get(name) == value for name, value in key.items()):
            return out
        raise RuntimeError(f"{meta_path} does not match k/seed/pool; pass --force")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    x = torch.from_numpy(emb).to(device)
    centers = minibatch_kmeans(
        x, ccfg["k"], ccfg["batch_size"], ccfg["iters"], cfg["seed"], ccfg["init_sample"]
    )
    labels, dists = assign(x, centers)
    if device.type == "cuda":
        torch.cuda.synchronize()
    fit_s = time.perf_counter() - t0

    labels = labels.cpu().numpy()
    dists = dists.cpu().numpy()
    pool = load_split(cfg, "pool").set_index("id").loc[ids]
    frame = pd.DataFrame({"id": ids, "cluster": labels, "distance": dists})
    sizes = np.bincount(labels, minlength=ccfg["k"])
    label_counts = (
        pd.crosstab(labels, pool["label"].to_numpy())
        .reindex(range(ccfg["k"]), fill_value=0)
        .to_numpy()
    )

    out.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out / "assignments.parquet", index=False)
    np.save(out / "centroids.npy", centers.cpu().numpy())
    meta = {
        **key,
        "device": str(device),
        "fit_s": fit_s,
        "inertia": float((dists**2).sum()),
        "sizes": sizes.tolist(),
        "empty_clusters": int((sizes == 0).sum()),
        "label_counts": label_counts.tolist(),
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    return out


def load_clusters(cfg: dict) -> dict[int, list[str]]:
    """Map cluster index -> sorted member IDs (every cluster index present, possibly empty)."""
    frame = pd.read_parquet(Path(cfg["cluster"]["dir"]) / "assignments.parquet")
    members = {c: [] for c in range(cfg["cluster"]["k"])}
    for c, group in frame.groupby("cluster"):
        members[int(c)] = sorted(group["id"])
    return members


def main() -> None:
    from .config import load_config

    p = argparse.ArgumentParser(description="Embed (if needed) and cluster the training pool.")
    p.add_argument("--config", default="configs/search.yaml")
    p.add_argument("--force", action="store_true", help="re-run clustering (not embedding)")
    p.add_argument("overrides", nargs="*")
    args = p.parse_args()
    cfg = load_config(args.config, args.overrides)
    prepare_splits(cfg)
    embed_pool(cfg)
    out = cluster_pool(cfg, force=args.force)
    meta = json.loads((out / "meta.json").read_text())
    print(json.dumps({k: v for k, v in meta.items() if k != "label_counts"}, indent=2))


if __name__ == "__main__":
    main()

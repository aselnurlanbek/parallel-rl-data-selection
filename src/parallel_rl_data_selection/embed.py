"""Batched sentence embeddings for the training pool, cached and keyed by example ID.

Only the pool is embedded; validation and test never enter clustering.
Outputs in ``embed.dir``: ``embeddings.npy`` (float32, L2-normalized, row i = ``ids.parquet`` row i),
``ids.parquet`` and ``meta.json`` (model, timing, and a digest of the ID order).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .data import ids_digest, load_split, prepare_splits


def embed_pool(cfg: dict, force: bool = False) -> Path:
    ecfg = cfg["embed"]
    out = Path(ecfg["dir"])
    pool = load_split(cfg, "pool")
    digest = ids_digest(pool["id"])
    meta_path = out / "meta.json"
    if meta_path.exists() and not force:
        meta = json.loads(meta_path.read_text())
        if meta["ids_sha256_16"] == digest and meta["model"] == ecfg["model"]:
            return out
        raise RuntimeError(f"{meta_path} does not match the current pool/model; pass --force")

    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()
    model = SentenceTransformer(ecfg["model"], device=device)
    model.max_seq_length = ecfg["max_length"]
    load_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    emb = model.encode(
        pool["text"].tolist(),
        batch_size=ecfg["batch_size"],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype(np.float32)
    if device == "cuda":
        torch.cuda.synchronize()
    encode_s = time.perf_counter() - t0

    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "embeddings.npy", emb)
    pool[["id"]].to_parquet(out / "ids.parquet", index=False)
    meta = {
        "model": ecfg["model"],
        "n": int(emb.shape[0]),
        "dim": int(emb.shape[1]),
        "ids_sha256_16": digest,
        "device": device,
        "gpu_name": torch.cuda.get_device_name() if device == "cuda" else None,
        "model_load_s": load_s,
        "encode_s": encode_s,
        "examples_per_s": len(pool) / encode_s,
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    return out


def load_embeddings(cfg: dict) -> tuple[list[str], np.ndarray]:
    out = Path(cfg["embed"]["dir"])
    ids = pd.read_parquet(out / "ids.parquet")["id"].tolist()
    emb = np.load(out / "embeddings.npy")
    if len(ids) != len(emb):
        raise RuntimeError("embeddings and ids are misaligned")
    return ids, emb


def main() -> None:
    from .config import load_config

    p = argparse.ArgumentParser(description="Embed the training pool.")
    p.add_argument("--config", default="configs/search.yaml")
    p.add_argument("--force", action="store_true")
    p.add_argument("overrides", nargs="*")
    args = p.parse_args()
    cfg = load_config(args.config, args.overrides)
    prepare_splits(cfg)
    out = embed_pool(cfg, force=args.force)
    print((out / "meta.json").read_text())


if __name__ == "__main__":
    main()

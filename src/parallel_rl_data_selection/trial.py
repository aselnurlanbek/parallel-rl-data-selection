"""One LoRA fine-tuning trial: train on a candidate subset, score on the validation split.

``TrialRunner`` loads the base model and tokenizes the data once. Each ``run`` call starts
from the same base weights with a fresh LoRA adapter, a re-initialized classification head
and a new optimizer, so the runner can stay resident (e.g. inside a Ray actor) across trials.
"""

from __future__ import annotations

import os

# Must be set before CUDA initializes for deterministic cuBLAS kernels.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import contextlib
import random
import socket
import time
from typing import Any, Iterable

import numpy as np
import torch
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from .data import LABEL_NAMES, ids_digest, load_split


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class TrialRunner:
    def __init__(
        self,
        cfg: dict,
        device: str | None = None,
        model: torch.nn.Module | None = None,
        tokenizer: Any | None = None,
        eval_splits: Iterable[str] = ("val",),
    ) -> None:
        self.cfg = cfg
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        on_gpu = self.device.type == "cuda"
        self.amp_dtype = getattr(torch, cfg["model"]["dtype"]) if on_gpu else None

        t0 = time.perf_counter()
        name = cfg["model"]["name"]
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"
        if model is None:
            model = AutoModelForSequenceClassification.from_pretrained(
                name,
                num_labels=len(LABEL_NAMES),
                dtype=self.amp_dtype or torch.float32,
            )
        model.config.pad_token_id = self.tokenizer.pad_token_id
        for p in model.parameters():
            p.requires_grad_(False)
        self.base = model.to(self.device)
        self.head_std = getattr(model.config, "initializer_range", 0.02)
        self.load_seconds = time.perf_counter() - t0

        t0 = time.perf_counter()
        self.eval_splits = tuple(eval_splits)
        if not set(self.eval_splits) <= {"val", "test"}:
            raise ValueError("eval_splits may contain only 'val' and 'test'")
        caps = {
            "val": cfg["train"].get("max_eval_examples"),
            "test": cfg["train"].get("max_test_examples"),
        }
        self.eval_data: dict[str, tuple[list[list[int]], np.ndarray]] = {}
        for split in self.eval_splits:
            frame = load_split(cfg, split)
            if caps[split]:
                frame = frame.sample(n=min(caps[split], len(frame)), random_state=cfg["seed"])
            self.eval_data[split] = (self._tokenize(frame["text"]), frame["label"].to_numpy())
        pool = load_split(cfg, "pool")
        self.pool_tokens = dict(zip(pool["id"], self._tokenize(pool["text"])))
        self.pool_labels = dict(zip(pool["id"], pool["label"].astype(int)))
        self.tokenize_seconds = time.perf_counter() - t0

    def _tokenize(self, texts: Iterable[str]) -> list[list[int]]:
        enc = self.tokenizer(
            list(texts), truncation=True, max_length=self.cfg["model"]["max_length"]
        )
        return enc["input_ids"]

    def _collate(self, seqs: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        width = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), width), self.tokenizer.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), width), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s)
            mask[i, : len(s)] = 1
        return ids.to(self.device), mask.to(self.device)

    def _autocast(self):
        if self.amp_dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(self.device.type, dtype=self.amp_dtype)

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _fresh_peft_model(self, seed: int) -> torch.nn.Module:
        """Re-seed, reset the head and attach a new LoRA adapter to the shared base."""
        set_seed(seed)
        head = self.base.score
        with torch.no_grad():
            gen = torch.Generator().manual_seed(seed)
            weight = torch.randn(head.weight.shape, generator=gen) * self.head_std
            head.weight.copy_(weight.to(head.weight))
            if head.bias is not None:
                head.bias.zero_()
        lcfg = self.cfg["lora"]
        peft_cfg = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=lcfg["r"],
            lora_alpha=lcfg["alpha"],
            lora_dropout=lcfg["dropout"],
            target_modules=lcfg["target_modules"],
            modules_to_save=["score"],
        )
        model = get_peft_model(self.base, peft_cfg)
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        return model

    def _release(self, model: torch.nn.Module) -> None:
        """Strip the adapter so the next trial starts from untouched base weights."""
        self.base = model.unload()
        if hasattr(self.base, "peft_config"):
            del self.base.peft_config
        for p in self.base.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def evaluate(self, model: torch.nn.Module, split: str = "val") -> dict[str, float]:
        model.eval()
        tokens, labels = self.eval_data[split]
        bs = self.cfg["train"]["eval_batch_size"]
        order = np.argsort([len(s) for s in tokens])
        preds = np.empty(len(order), dtype=int)
        for start in range(0, len(order), bs):
            idx = order[start : start + bs]
            ids, mask = self._collate([tokens[i] for i in idx])
            with self._autocast():
                logits = model(input_ids=ids, attention_mask=mask).logits
            preds[idx] = logits.argmax(-1).cpu().numpy()
        return {
            f"{split}_macro_f1": float(f1_score(labels, preds, average="macro")),
            f"{split}_accuracy": float(accuracy_score(labels, preds)),
            f"{split}_n": int(len(labels)),
        }

    def run(self, example_ids: list[str], train_steps: int, seed: int) -> dict[str, Any]:
        """Train a fresh adapter on ``example_ids`` for ``train_steps`` and score it."""
        tcfg = self.cfg["train"]
        ids = sorted(example_ids)
        if len(set(ids)) != len(ids):
            raise ValueError("example_ids contains duplicates")
        missing = [i for i in ids if i not in self.pool_tokens]
        if missing:
            raise ValueError(f"{len(missing)} ids are not in the training pool, e.g. {missing[0]}")
        torch.use_deterministic_algorithms(True, warn_only=True)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        started_at = time.time()
        t0 = time.perf_counter()
        model = self._fresh_peft_model(seed)
        trainable = [p for p in model.parameters() if p.requires_grad]
        optim = torch.optim.AdamW(trainable, lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
        sched = get_linear_schedule_with_warmup(
            optim, int(tcfg["warmup_ratio"] * train_steps), train_steps
        )
        bs = tcfg["batch_size"]
        rng = np.random.default_rng(seed)
        needed = train_steps * bs
        stream = np.concatenate(
            [rng.permutation(len(ids)) for _ in range(-(-needed // len(ids)))]
        )[:needed]
        self._sync()
        setup_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        model.train()
        losses = []
        try:
            for step in range(train_steps):
                batch = [ids[i] for i in stream[step * bs : (step + 1) * bs]]
                input_ids, mask = self._collate([self.pool_tokens[i] for i in batch])
                labels = torch.tensor([self.pool_labels[i] for i in batch], device=self.device)
                with self._autocast():
                    out = model(input_ids=input_ids, attention_mask=mask, labels=labels)
                out.loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optim.step()
                sched.step()
                optim.zero_grad(set_to_none=True)
                losses.append(out.loss.item())
            self._sync()
            train_s = time.perf_counter() - t0

            t0 = time.perf_counter()
            metrics = {}
            for split in self.eval_splits:
                metrics.update(self.evaluate(model, split))
            self._sync()
            eval_s = time.perf_counter() - t0
        finally:
            self._release(model)

        on_gpu = self.device.type == "cuda"
        return {
            "seed": seed,
            "train_steps": train_steps,
            "batch_size": bs,
            "subset_size": len(ids),
            "subset_sha256_16": ids_digest(ids),
            "epochs": train_steps * bs / len(ids),
            **metrics,
            "train_loss_last20": float(np.mean(losses[-20:])),
            "setup_s": setup_s,
            "train_s": train_s,
            "eval_s": eval_s,
            "total_s": setup_s + train_s + eval_s,
            "train_examples_per_s": needed / train_s,
            "peak_mem_gb": torch.cuda.max_memory_allocated(self.device) / 2**30 if on_gpu else None,
            "device": str(self.device),
            "gpu_name": torch.cuda.get_device_name(self.device) if on_gpu else None,
            "host": socket.gethostname(),
            "started_at": started_at,
            "ended_at": time.time(),
        }

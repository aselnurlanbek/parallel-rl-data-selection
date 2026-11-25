"""Trial runner checks on a tiny random Qwen3 model (CPU). Needs the Qwen3 tokenizer."""

import numpy as np
import pytest
import torch

from parallel_rl_data_selection.data import build_splits
from test_data import fake_frames

pytestmark = pytest.mark.network


@pytest.fixture(scope="module")
def runner(tmp_path_factory):
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForSequenceClassification

    from parallel_rl_data_selection.trial import TrialRunner

    data_dir = tmp_path_factory.mktemp("splits")
    train, test = fake_frames(n_train=300, n_test=50)
    for name, frame in build_splits(train, test, val_size=60, seed=0).items():
        frame.to_parquet(data_dir / f"{name}.parquet", index=False)

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    torch.manual_seed(0)
    model = Qwen3ForSequenceClassification(
        Qwen3Config(
            vocab_size=len(tok),
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            num_labels=4,
        )
    )
    cfg = {
        "seed": 0,
        "data": {"dir": str(data_dir)},
        "model": {"name": "tiny", "max_length": 32, "dtype": "bfloat16"},
        "lora": {"r": 4, "alpha": 8, "dropout": 0.0, "target_modules": ["q_proj", "v_proj"]},
        "train": {
            "batch_size": 8,
            "lr": 1e-3,
            "warmup_ratio": 0.1,
            "weight_decay": 0.0,
            "eval_batch_size": 32,
        },
    }
    return TrialRunner(cfg, device="cpu", model=model, tokenizer=tok, eval_splits=("val", "test"))


def base_checksum(runner):
    return sum(p.detach().double().sum().item() for p in runner.base.parameters())


def pool_subset(runner, n=40):
    ids = sorted(runner.pool_tokens)
    return list(np.random.default_rng(0).choice(ids, size=n, replace=False))


def test_same_seed_reproduces_and_base_is_untouched(runner):
    subset = pool_subset(runner)
    head_before = runner.base.score.weight.clone()
    before = base_checksum(runner)
    a = runner.run(subset, train_steps=6, seed=3)
    # The head is re-initialized per trial, so compare everything except it.
    runner.base.score.weight.data.copy_(head_before)
    assert base_checksum(runner) == pytest.approx(before, abs=0, rel=0)
    b = runner.run(subset, train_steps=6, seed=3)
    assert a["train_loss_last20"] == b["train_loss_last20"]
    assert a["val_macro_f1"] == b["val_macro_f1"]
    assert a["subset_sha256_16"] == b["subset_sha256_16"]


def test_different_seed_changes_training(runner):
    subset = pool_subset(runner)
    a = runner.run(subset, train_steps=6, seed=1)
    b = runner.run(subset, train_steps=6, seed=2)
    assert a["train_loss_last20"] != b["train_loss_last20"]


def test_no_adapter_left_on_base(runner):
    runner.run(pool_subset(runner), train_steps=2, seed=0)
    names = [n for n, _ in runner.base.named_modules()]
    assert not any("lora_" in n or "modules_to_save" in n for n in names)
    assert not any(p.requires_grad for p in runner.base.parameters())


def test_record_fields(runner):
    rec = runner.run(pool_subset(runner, n=20), train_steps=3, seed=0)
    assert rec["subset_size"] == 20
    assert 0.0 <= rec["val_macro_f1"] <= 1.0
    assert rec["total_s"] == pytest.approx(rec["setup_s"] + rec["train_s"] + rec["eval_s"])
    assert rec["epochs"] == pytest.approx(3 * 8 / 20)


def test_rejects_ids_outside_pool(runner):
    val_like = [i for i in (f"train-{k}" for k in range(300)) if i not in runner.pool_tokens]
    with pytest.raises(ValueError, match="not in the training pool"):
        runner.run(val_like[:5], train_steps=1, seed=0)
    with pytest.raises(ValueError, match="duplicates"):
        runner.run(pool_subset(runner, 5) * 2, train_steps=1, seed=0)


def test_scores_val_and_test(runner):
    rec = runner.run(pool_subset(runner, n=20), train_steps=2, seed=0)
    assert rec["val_n"] == 60 and rec["test_n"] == 50
    assert 0.0 <= rec["test_macro_f1"] <= 1.0 and 0.0 <= rec["test_accuracy"] <= 1.0

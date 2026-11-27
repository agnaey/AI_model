"""Tests for training from scratch, fine-tuning, perplexity, and inference."""

from __future__ import annotations

from pathlib import Path

import pytest

from personal_ai.inference.generator import (
    LocalGenerator,
    get_training_logs,
    list_checkpoints,
)
from personal_ai.training.trainer import TrainConfig, train_model


def test_train_from_scratch_fine_tune_and_inference(tmp_path: Path) -> None:
    corpus = (
        "User: What is AI?\nAssistant: AI is local intelligence.\n" * 12
    )
    cfg = TrainConfig(
        batch_size=4,
        block_size=24,
        n_layer=1,
        n_head=2,
        n_embd=16,
        max_iters=10,
        eval_interval=5,
        tokenizer_type="char",
        model_name="test_gpt",
        version="v1",
        checkpoint_dir=str(tmp_path),
    )
    res1 = train_model(corpus_text=corpus, config=cfg)
    ckpt1 = Path(str(res1["checkpoint_path"]))
    assert ckpt1.exists()
    assert res1["final_metrics"]["train_ppl"] > 0

    # Fine-tune into v2
    cfg_ft = TrainConfig(
        batch_size=4,
        block_size=24,
        max_iters=6,
        eval_interval=3,
        model_name="test_gpt",
        version="v2",
        checkpoint_dir=str(tmp_path),
    )
    res2 = train_model(corpus_text=corpus, config=cfg_ft, fine_tune_from=ckpt1)
    ckpt2 = Path(str(res2["checkpoint_path"]))
    assert ckpt2.exists()

    ckpts = list_checkpoints(tmp_path)
    assert len(ckpts) == 2
    logs = get_training_logs(tmp_path)
    assert len(logs) == 2

    gen = LocalGenerator(ckpt2)
    out = gen.generate("User: What", max_new_tokens=15)
    assert isinstance(out, str)
    assert len(out) > 0
    assert "\nUser:" not in out
    assert "<eos>" not in out
    ppl = gen.compute_perplexity("User: What is AI?")
    assert ppl > 0.0 and ppl < float("inf")


def test_train_bpe_and_empty_corpus_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        train_model(corpus_text="   ", config=TrainConfig(checkpoint_dir=str(tmp_path)))
    with pytest.raises(ValueError):
        train_model(corpus_text="hello world " * 10, config=TrainConfig(max_iters=0, checkpoint_dir=str(tmp_path)))
    with pytest.raises(ValueError):
        train_model(corpus_text="hello world " * 10, config=TrainConfig(version="../evil", checkpoint_dir=str(tmp_path)))

    corpus = "local python machine learning model training " * 15
    cfg = TrainConfig(
        batch_size=4,
        block_size=16,
        n_layer=1,
        n_head=2,
        n_embd=16,
        max_iters=6,
        eval_interval=3,
        tokenizer_type="bpe",
        bpe_vocab_size=64,
        model_name="test_bpe_gpt",
        version="v1",
        checkpoint_dir=str(tmp_path),
    )
    res = train_model(corpus_text=corpus, config=cfg)
    gen = LocalGenerator(str(res["checkpoint_path"]))
    assert isinstance(gen.generate("local", max_new_tokens=6), str)

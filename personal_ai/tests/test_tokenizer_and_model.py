"""Tests for tokenizers, dataset, and MiniGPT Transformer architecture."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from personal_ai.datasets.dataset import TextDataset, prepare_dataset
from personal_ai.models.transformer import GPTConfig, MiniGPT
from personal_ai.tokenizer.bpe_tokenizer import SimpleBPETokenizer
from personal_ai.tokenizer.char_tokenizer import CharTokenizer


def test_char_tokenizer_roundtrip_and_persistence(tmp_path: Path) -> None:
    tok = CharTokenizer.from_text("hello world!")
    ids = tok.encode("hello")
    assert tok.decode(ids) == "hello"

    # Unknown character maps to unk_id and is skipped on decode(skip_special_tokens=True)
    unk_ids = tok.encode("hello?")
    assert tok.unk_id in unk_ids
    assert tok.decode(unk_ids, skip_special_tokens=True) == "hello"

    save_path = tmp_path / "char_tok.json"
    tok.save(save_path)
    loaded = CharTokenizer.load(save_path)
    assert loaded.vocab_size == tok.vocab_size
    assert loaded.encode("world") == tok.encode("world")


def test_bpe_tokenizer_train_encode_decode_save_load(tmp_path: Path) -> None:
    corpus = "hello world hello there hello world local ai model local ai"
    tok = SimpleBPETokenizer()
    tok.train(corpus, vocab_size=40)
    assert tok.vocab_size > 10
    ids = tok.encode("hello world")
    decoded = tok.decode(ids)
    assert decoded == "hello world"

    save_path = tmp_path / "bpe_tok.json"
    tok.save(save_path)
    loaded = SimpleBPETokenizer.load(save_path)
    assert loaded.encode("local ai") == tok.encode("local ai")


def test_text_dataset_and_error_on_short_input() -> None:
    with pytest.raises(ValueError):
        TextDataset([1, 2, 3], block_size=4)

    ds = TextDataset(list(range(20)), block_size=4)
    assert len(ds) == 16
    x, y = ds[0]
    assert x.shape == (4,)
    assert y.shape == (4,)
    assert torch.equal(x[1:], y[:-1])


def test_prepare_dataset_repeats_short_text(tmp_path: Path) -> None:
    tok = CharTokenizer.from_text("abc")
    bundle = prepare_dataset("abc", tok, block_size=8, processed_dir=tmp_path)
    assert len(bundle["train_dataset"]) > 0  # type: ignore[arg-type]
    assert (tmp_path / "dataset_meta.json").exists()


def test_minigpt_forward_causal_mask_and_generate() -> None:
    cfg = GPTConfig(vocab_size=32, block_size=16, n_layer=2, n_head=2, n_embd=16, dropout=0.0)
    model = MiniGPT(cfg)
    model.eval()
    assert model.count_parameters() > 0

    x1 = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    x2 = torch.tensor([[1, 2, 9, 10]], dtype=torch.long)

    logits1, _ = model(x1)
    logits2, _ = model(x2)
    assert logits1.shape == (1, 4, 32)
    # Causal masking: positions 0 and 1 must be identical regardless of future tokens 2, 3
    assert torch.allclose(logits1[:, :2, :], logits2[:, :2, :], atol=1e-5)

    # Exceeding block_size raises ValueError
    too_long = torch.zeros((1, 20), dtype=torch.long)
    with pytest.raises(ValueError):
        model(too_long)

    # Autoregressive generation
    out = model.generate(torch.tensor([[1, 2]], dtype=torch.long), max_new_tokens=5)
    assert out.shape == (1, 7)

    # Empty conditioning sequence raises ValueError
    with pytest.raises(ValueError):
        model.generate(torch.zeros((1, 0), dtype=torch.long), max_new_tokens=2)

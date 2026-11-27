"""Dataset preparation and PyTorch Dataset for next-token language modeling."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

import torch
from torch.utils.data import Dataset


class TokenizerProtocol(Protocol):
    @property
    def vocab_size(self) -> int: ...
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]: ...
    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str: ...


class TextDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Sliding-window next-token prediction dataset."""

    def __init__(self, token_ids: list[int], block_size: int, stride: int = 1) -> None:
        if len(token_ids) <= block_size:
            raise ValueError(
                f"Token sequence length ({len(token_ids)}) must exceed block_size ({block_size})."
            )
        self.data = torch.tensor(token_ids, dtype=torch.long)
        self.block_size = block_size
        self.stride = max(1, stride)
        self.indices = list(range(0, len(token_ids) - block_size, self.stride))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = self.indices[idx]
        x = self.data[start : start + self.block_size]
        y = self.data[start + 1 : start + self.block_size + 1]
        return x, y


def default_corpus_path() -> Path:
    return Path(__file__).resolve().parent / "raw" / "knowledge_corpus.txt"


def load_corpus(path: str | Path | None = None) -> str:
    """Load raw text corpus from disk."""
    target = Path(path) if path is not None else default_corpus_path()
    return target.read_text(encoding="utf-8")


def prepare_dataset(
    text: str,
    tokenizer: TokenizerProtocol,
    block_size: int = 64,
    train_ratio: float = 0.9,
    processed_dir: str | Path | None = None,
) -> dict[str, object]:
    """Encode text, split into train/val token IDs, and optionally save metadata."""
    token_ids = tokenizer.encode(text)
    if len(token_ids) <= block_size + 2:
        # Repeat short text so small custom datasets still train cleanly
        repeat_factor = (block_size * 4) // max(1, len(token_ids)) + 2
        token_ids = token_ids * repeat_factor

    split_idx = max(block_size + 1, int(len(token_ids) * train_ratio))
    split_idx = min(split_idx, len(token_ids) - (block_size + 1))

    train_ids = token_ids[:split_idx]
    val_ids = token_ids[split_idx:]

    if processed_dir is not None:
        out_dir = Path(processed_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "total_tokens": len(token_ids),
            "train_tokens": len(train_ids),
            "val_tokens": len(val_ids),
            "block_size": block_size,
            "vocab_size": tokenizer.vocab_size,
        }
        (out_dir / "dataset_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {
        "train_ids": train_ids,
        "val_ids": val_ids,
        "train_dataset": TextDataset(train_ids, block_size=block_size),
        "val_dataset": TextDataset(val_ids, block_size=block_size),
    }

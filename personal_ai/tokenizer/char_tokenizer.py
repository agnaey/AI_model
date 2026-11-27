"""Character-level tokenizer built from scratch (100% local, zero dependencies)."""

from __future__ import annotations

import json
from pathlib import Path


class CharTokenizer:
    """Simple, deterministic character-level tokenizer with special tokens."""

    PAD_TOKEN = "<pad>"
    UNK_TOKEN = "<unk>"
    BOS_TOKEN = "<bos>"
    EOS_TOKEN = "<eos>"

    def __init__(self, chars: list[str] | None = None) -> None:
        specials = [self.PAD_TOKEN, self.UNK_TOKEN, self.BOS_TOKEN, self.EOS_TOKEN]
        vocab = list(specials)
        if chars:
            for ch in sorted(set(chars)):
                if ch not in specials:
                    vocab.append(ch)
        self.itos: list[str] = vocab
        self.stoi: dict[str, int] = {tok: i for i, tok in enumerate(self.itos)}

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        """Build vocabulary from a training corpus string."""
        return cls(chars=list(text))

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    @property
    def pad_id(self) -> int:
        return self.stoi[self.PAD_TOKEN]

    @property
    def unk_id(self) -> int:
        return self.stoi[self.UNK_TOKEN]

    @property
    def bos_id(self) -> int:
        return self.stoi[self.BOS_TOKEN]

    @property
    def eos_id(self) -> int:
        return self.stoi[self.EOS_TOKEN]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        """Encode a string into a list of token IDs."""
        ids = [self.stoi.get(ch, self.unk_id) for ch in text]
        if add_special_tokens:
            return [self.bos_id] + ids + [self.eos_id]
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        """Decode a list of token IDs back into a string."""
        special_ids = {self.pad_id, self.unk_id, self.bos_id, self.eos_id}
        chars: list[str] = []
        for idx in ids:
            if skip_special_tokens and idx in special_ids:
                continue
            if 0 <= idx < len(self.itos):
                chars.append(self.itos[idx])
        return "".join(chars)

    def to_dict(self) -> dict[str, object]:
        return {"type": "char", "itos": self.itos}

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "CharTokenizer":
        tok = cls()
        itos = list(data["itos"])  # type: ignore[arg-type]
        tok.itos = itos
        tok.stoi = {t: i for i, t in enumerate(itos)}
        return tok

    def save(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CharTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)

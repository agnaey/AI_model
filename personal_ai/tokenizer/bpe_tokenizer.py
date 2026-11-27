"""Lightweight subword Byte-Pair Encoding (BPE) tokenizer from scratch."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path


class SimpleBPETokenizer:
    """Educational, 100% local subword BPE tokenizer."""

    PAD_TOKEN = "<pad>"
    UNK_TOKEN = "<unk>"
    BOS_TOKEN = "<bos>"
    EOS_TOKEN = "<eos>"
    END_OF_WORD = "</w>"

    def __init__(self) -> None:
        self.specials = [self.PAD_TOKEN, self.UNK_TOKEN, self.BOS_TOKEN, self.EOS_TOKEN]
        self.itos: list[str] = list(self.specials)
        self.stoi: dict[str, int] = {t: i for i, t in enumerate(self.itos)}
        self.merges: list[tuple[str, str]] = []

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

    def train(self, text: str, vocab_size: int = 256) -> None:
        """Train BPE merges on local text until target vocab_size is reached."""
        words = text.split()
        word_freqs: Counter[tuple[str, ...]] = Counter()
        base_chars: set[str] = set()

        for word in words:
            symbols = tuple(list(word) + [self.END_OF_WORD])
            word_freqs[symbols] += 1
            base_chars.update(symbols)

        self.itos = list(self.specials) + sorted(base_chars)
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        self.merges = []

        while len(self.itos) < vocab_size and word_freqs:
            pair_counts: Counter[tuple[str, str]] = Counter()
            for symbols, freq in word_freqs.items():
                for i in range(len(symbols) - 1):
                    pair_counts[(symbols[i], symbols[i + 1])] += freq

            if not pair_counts:
                break

            best_pair, best_count = pair_counts.most_common(1)[0]
            if best_count < 2:
                break

            merged_token = best_pair[0] + best_pair[1]
            self.merges.append(best_pair)
            if merged_token not in self.stoi:
                self.stoi[merged_token] = len(self.itos)
                self.itos.append(merged_token)

            new_word_freqs: Counter[tuple[str, ...]] = Counter()
            for symbols, freq in word_freqs.items():
                new_word_freqs[self._merge_symbols(symbols, best_pair)] += freq
            word_freqs = new_word_freqs

    @staticmethod
    def _merge_symbols(symbols: tuple[str, ...], pair: tuple[str, str]) -> tuple[str, ...]:
        merged: list[str] = []
        i = 0
        while i < len(symbols):
            if i < len(symbols) - 1 and symbols[i] == pair[0] and symbols[i + 1] == pair[1]:
                merged.append(pair[0] + pair[1])
                i += 2
            else:
                merged.append(symbols[i])
                i += 1
        return tuple(merged)

    def _encode_word(self, word: str) -> list[int]:
        symbols: tuple[str, ...] = tuple(list(word) + [self.END_OF_WORD])
        for pair in self.merges:
            symbols = self._merge_symbols(symbols, pair)
        return [self.stoi.get(sym, self.unk_id) for sym in symbols]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        """Encode text into BPE token IDs."""
        ids: list[int] = []
        for word in text.split():
            ids.extend(self._encode_word(word))
        if add_special_tokens:
            return [self.bos_id] + ids + [self.eos_id]
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        """Decode BPE token IDs back into readable text."""
        special_ids = {self.pad_id, self.unk_id, self.bos_id, self.eos_id}
        tokens: list[str] = []
        for idx in ids:
            if skip_special_tokens and idx in special_ids:
                continue
            if 0 <= idx < len(self.itos):
                tokens.append(self.itos[idx])
        joined = "".join(tokens)
        return joined.replace(self.END_OF_WORD, " ").strip()

    def to_dict(self) -> dict[str, object]:
        return {
            "type": "bpe",
            "itos": self.itos,
            "merges": [list(p) for p in self.merges],
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "SimpleBPETokenizer":
        tok = cls()
        tok.itos = list(data["itos"])  # type: ignore[arg-type]
        tok.stoi = {t: i for i, t in enumerate(tok.itos)}
        tok.merges = [(p[0], p[1]) for p in data["merges"]]  # type: ignore[index]
        return tok

    def save(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "SimpleBPETokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)

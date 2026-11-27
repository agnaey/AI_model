"""Local inference and model version management for MiniGPT."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from personal_ai.environment.device import get_device
from personal_ai.models.transformer import GPTConfig, MiniGPT
from personal_ai.tokenizer.bpe_tokenizer import SimpleBPETokenizer
from personal_ai.tokenizer.char_tokenizer import CharTokenizer


def default_checkpoints_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "models" / "checkpoints"


def list_checkpoints(checkpoint_dir: str | Path | None = None) -> list[dict[str, object]]:
    """List available saved model checkpoints sorted by modification time (newest first)."""
    ckpt_dir = Path(checkpoint_dir) if checkpoint_dir else default_checkpoints_dir()
    if not ckpt_dir.exists():
        return []
    files = sorted(ckpt_dir.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    return [
        {
            "name": f.stem,
            "filename": f.name,
            "path": str(f),
            "size_kb": round(f.stat().st_size / 1024.0, 2),
        }
        for f in files
    ]


def get_training_logs(checkpoint_dir: str | Path | None = None) -> list[dict[str, object]]:
    """Return recorded training runs from training_log.json."""
    ckpt_dir = Path(checkpoint_dir) if checkpoint_dir else default_checkpoints_dir()
    log_path = ckpt_dir / "training_log.json"
    if not log_path.exists():
        return []
    try:
        return json.loads(log_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []


class LocalGenerator:
    """Loads a local MiniGPT checkpoint and generates text autoregressively."""

    def __init__(self, checkpoint_path: str | Path) -> None:
        self.device = get_device()
        self.checkpoint_path = Path(checkpoint_path)
        ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)

        tok_data = ckpt["tokenizer"]
        if tok_data["type"] == "bpe":
            self.tokenizer: CharTokenizer | SimpleBPETokenizer = SimpleBPETokenizer.from_dict(tok_data)
        else:
            self.tokenizer = CharTokenizer.from_dict(tok_data)

        self.config = GPTConfig.from_dict(ckpt["model_config"])
        self.model = MiniGPT(self.config).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        self.metadata = {
            "model_name": ckpt.get("model_name", self.checkpoint_path.stem),
            "version": ckpt.get("version", "unknown"),
            "metrics": ckpt.get("metrics", {}),
            "parameters": self.model.count_parameters(),
            "device": str(self.device),
        }

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 100,
        temperature: float = 0.8,
        top_k: int | None = 20,
        stop_sequences: tuple[str, ...] = ("\nUser:", "<eos>"),
    ) -> str:
        """Generate continuation text for a prompt, stopping cleanly at turn/EOS markers."""
        ids = self.tokenizer.encode(prompt)
        if not ids:
            ids = [self.tokenizer.bos_id]
        idx = torch.tensor([ids[-self.config.block_size :]], dtype=torch.long, device=self.device)
        out = self.model.generate(
            idx, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k
        )
        generated_ids = out[0, len(ids[-self.config.block_size :]) :].tolist()
        eos_id = getattr(self.tokenizer, "eos_id", None)
        if eos_id is not None and eos_id in generated_ids:
            generated_ids = generated_ids[: generated_ids.index(eos_id)]

        text = self.tokenizer.decode(generated_ids)
        for marker in stop_sequences:
            if marker and marker in text:
                text = text[: text.index(marker)]
        return text.strip()

    @torch.no_grad()
    def compute_perplexity(self, text: str) -> float:
        """Evaluate perplexity of a given text under the loaded model."""
        ids = self.tokenizer.encode(text)
        if len(ids) < 2:
            return float("inf")
        ids = ids[: self.config.block_size + 1]
        x = torch.tensor([ids[:-1]], dtype=torch.long, device=self.device)
        y = torch.tensor([ids[1:]], dtype=torch.long, device=self.device)
        logits, loss = self.model(x, y)
        if loss is None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        return float(math.exp(min(float(loss.item()), 20.0)))

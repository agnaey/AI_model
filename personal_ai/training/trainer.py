"""Training and fine-tuning pipeline for MiniGPT (CPU + automatic CUDA)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Callable

import torch
from torch.utils.data import DataLoader

from personal_ai.datasets.dataset import load_corpus, prepare_dataset
from personal_ai.environment.device import get_device
from personal_ai.models.transformer import GPTConfig, MiniGPT
from personal_ai.tokenizer.bpe_tokenizer import SimpleBPETokenizer
from personal_ai.tokenizer.char_tokenizer import CharTokenizer


@dataclass
class TrainConfig:
    batch_size: int = 16
    block_size: int = 64
    n_layer: int = 2
    n_head: int = 4
    n_embd: int = 64
    dropout: float = 0.1
    max_iters: int = 150
    eval_interval: int = 30
    learning_rate: float = 3e-3
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    tokenizer_type: str = "char"  # "char" or "bpe"
    bpe_vocab_size: int = 256
    model_name: str = "personal_mini_gpt"
    version: str = "v1"
    checkpoint_dir: str = str(
        Path(__file__).resolve().parents[1] / "models" / "checkpoints"
    )


def _compute_perplexity(loss_val: float) -> float:
    return float(math.exp(min(loss_val, 20.0)))


@torch.no_grad()
def evaluate_loss(
    model: MiniGPT, loader: DataLoader, device: torch.device, max_batches: int = 10
) -> float:
    """Compute average cross-entropy loss over up to max_batches."""
    model.eval()
    losses: list[float] = []
    for i, (x, y) in enumerate(loader):
        if i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        if loss is not None:
            losses.append(float(loss.item()))
    model.train()
    return sum(losses) / max(1, len(losses))


def _append_training_log(checkpoint_dir: Path, entry: dict[str, object]) -> None:
    log_path = checkpoint_dir / "training_log.json"
    history: list[dict[str, object]] = []
    if log_path.exists():
        try:
            history = json.loads(log_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            history = []
    history.append(entry)
    log_path.write_text(json.dumps(history, indent=2), encoding="utf-8")


def train_model(
    corpus_path: str | Path | None = None,
    corpus_text: str | None = None,
    config: TrainConfig | None = None,
    fine_tune_from: str | Path | None = None,
    progress_callback: Callable[[dict[str, object]], None] | None = None,
) -> dict[str, object]:
    """Train MiniGPT from scratch or fine-tune from an existing checkpoint."""
    cfg = config or TrainConfig()
    if cfg.max_iters < 1:
        raise ValueError("max_iters must be at least 1.")
    if not cfg.version or "/" in cfg.version or "\\" in cfg.version or ".." in cfg.version:
        raise ValueError("Invalid model version tag.")
    device = get_device()
    torch.manual_seed(42)

    text = corpus_text if corpus_text is not None else load_corpus(corpus_path)
    if not text.strip():
        raise ValueError("Training corpus cannot be empty.")

    ckpt_dir = Path(cfg.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if fine_tune_from is not None:
        ckpt = torch.load(fine_tune_from, map_location=device, weights_only=False)
        tok_data = ckpt["tokenizer"]
        if tok_data["type"] == "bpe":
            tokenizer: CharTokenizer | SimpleBPETokenizer = SimpleBPETokenizer.from_dict(tok_data)
        else:
            tokenizer = CharTokenizer.from_dict(tok_data)
        gpt_cfg = GPTConfig.from_dict(ckpt["model_config"])
        model = MiniGPT(gpt_cfg).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        cfg.block_size = gpt_cfg.block_size
    else:
        if cfg.tokenizer_type == "bpe":
            tokenizer = SimpleBPETokenizer()
            tokenizer.train(text, vocab_size=cfg.bpe_vocab_size)
        else:
            tokenizer = CharTokenizer.from_text(text)

        gpt_cfg = GPTConfig(
            vocab_size=tokenizer.vocab_size,
            block_size=cfg.block_size,
            n_layer=cfg.n_layer,
            n_head=cfg.n_head,
            n_embd=cfg.n_embd,
            dropout=cfg.dropout,
        )
        model = MiniGPT(gpt_cfg).to(device)

    processed_dir = Path(__file__).resolve().parents[1] / "datasets" / "processed"
    data_bundle = prepare_dataset(
        text=text,
        tokenizer=tokenizer,
        block_size=gpt_cfg.block_size,
        processed_dir=processed_dir,
    )
    train_loader = DataLoader(
        data_bundle["train_dataset"], batch_size=cfg.batch_size, shuffle=True  # type: ignore[arg-type]
    )
    val_loader = DataLoader(
        data_bundle["val_dataset"], batch_size=cfg.batch_size, shuffle=False  # type: ignore[arg-type]
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )

    model.train()
    train_iter = iter(train_loader)
    history: list[dict[str, float]] = []

    for step in range(1, cfg.max_iters + 1):
        try:
            x, y = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            x, y = next(train_iter)

        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        _, loss = model(x, y)
        assert loss is not None
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()

        if step == 1 or step % cfg.eval_interval == 0 or step == cfg.max_iters:
            train_loss = evaluate_loss(model, train_loader, device, max_batches=5)
            val_loss = evaluate_loss(model, val_loader, device, max_batches=5)
            metrics = {
                "step": float(step),
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_ppl": _compute_perplexity(train_loss),
                "val_ppl": _compute_perplexity(val_loss),
            }
            history.append(metrics)
            if progress_callback is not None:
                progress_callback(metrics)

    final_metrics = history[-1]
    ckpt_filename = f"{cfg.model_name}_{cfg.version}.pt"
    ckpt_path = ckpt_dir / ckpt_filename

    payload = {
        "model_name": cfg.model_name,
        "version": cfg.version,
        "model_config": gpt_cfg.to_dict(),
        "train_config": asdict(cfg),
        "tokenizer": tokenizer.to_dict(),
        "model_state_dict": model.state_dict(),
        "metrics": final_metrics,
        "fine_tuned_from": str(fine_tune_from) if fine_tune_from else None,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    torch.save(payload, ckpt_path)

    log_entry = {
        "model_name": cfg.model_name,
        "version": cfg.version,
        "checkpoint": str(ckpt_path),
        "device": str(device),
        "parameters": model.count_parameters(),
        "fine_tuned_from": str(fine_tune_from) if fine_tune_from else None,
        "final_metrics": final_metrics,
        "timestamp": payload["created_at"],
    }
    _append_training_log(ckpt_dir, log_entry)

    return {
        "checkpoint_path": str(ckpt_path),
        "device": str(device),
        "parameters": model.count_parameters(),
        "history": history,
        "final_metrics": final_metrics,
    }

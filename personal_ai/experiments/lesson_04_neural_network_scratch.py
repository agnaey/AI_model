"""Lesson 4 (Phase 4): First Neural Network from Scratch in PyTorch.

Covers:
1. Custom nn.Module layers and activations (ReLU, Sigmoid, GELU).
2. Forward pass, CrossEntropyLoss, backpropagation (.backward()).
3. Optimizers (AdamW / SGD) and training loop on a non-linear XOR-like dataset.
4. Saving and reloading model weights (state_dict) with automatic CPU/CUDA support.
"""

from __future__ import annotations

from pathlib import Path
import tempfile

import torch
import torch.nn as nn

from personal_ai.environment.device import get_device


class CustomMLP(nn.Module):
    """Multi-Layer Perceptron built with explicit PyTorch layers & activations."""

    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.act1 = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.act2 = nn.ReLU()
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act1(self.fc1(x))
        x = self.act2(self.fc2(x))
        return self.head(x)


def make_xor_dataset(n_samples: int = 400, seed: int = 42) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a 2D XOR classification dataset (not linearly separable)."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.rand(n_samples, 2, generator=gen) * 2.0 - 1.0  # [-1, 1]^2
    y = ((x[:, 0] > 0) ^ (x[:, 1] > 0)).long()
    return x, y


def train_and_evaluate(
    epochs: int = 120,
    lr: float = 0.05,
    save_path: Path | None = None,
) -> dict[str, object]:
    """Train CustomMLP on XOR, save/load state_dict, and verify accuracy."""
    torch.manual_seed(42)
    device = get_device()
    x, y = make_xor_dataset()
    x, y = x.to(device), y.to(device)

    model = CustomMLP(input_dim=2, hidden_dim=16, num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    losses: list[float] = []
    for _ in range(epochs):
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))

    with torch.no_grad():
        preds = model(x).argmax(dim=-1)
        accuracy = float((preds == y).float().mean().item())

    # Save and reload checkpoint
    cleanup = False
    if save_path is None:
        tmp_dir = tempfile.mkdtemp()
        save_path = Path(tmp_dir) / "custom_mlp.pt"
        cleanup = True
    else:
        save_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), save_path)

    reloaded = CustomMLP(input_dim=2, hidden_dim=16, num_classes=2).to(device)
    reloaded.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
    reloaded.eval()

    with torch.no_grad():
        reloaded_preds = reloaded(x).argmax(dim=-1)
        reloaded_accuracy = float((reloaded_preds == y).float().mean().item())

    if cleanup and save_path.exists():
        save_path.unlink()

    return {
        "device": str(device),
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "accuracy": accuracy,
        "reloaded_accuracy": reloaded_accuracy,
    }


def run_lesson() -> dict[str, object]:
    return train_and_evaluate()


def main() -> None:
    res = run_lesson()
    print("=== Lesson 4: Neural Network from Scratch (PyTorch) ===")
    print(f"Device: {res['device']}")
    print(f"Initial loss: {res['initial_loss']:.4f} -> Final loss: {res['final_loss']:.4f}")
    print(f"Accuracy: {res['accuracy']:.4f} (Reloaded: {res['reloaded_accuracy']:.4f})")


if __name__ == "__main__":
    main()

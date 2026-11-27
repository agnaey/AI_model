"""Lesson 1: Your First PyTorch Program (CPU/CUDA-ready).

Demonstrates:
1. Checking PyTorch version and available compute device (CPU vs CUDA).
2. Creating tensors (PyTorch's core data structure).
3. Performing matrix multiplication.
4. Tracking gradients automatically with autograd (.backward()).
"""

import torch


def main() -> None:
    # 1. Check PyTorch version and hardware device
    print(f"PyTorch version: {torch.__version__}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # 2. Create two small tensors (2x2 matrices)
    weights = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device)
    inputs = torch.tensor([[5.0, 6.0], [7.0, 8.0]], device=device)

    # 3. Matrix multiplication
    output = weights @ inputs
    print("\nMatrix multiplication (weights @ inputs):")
    print(output)

    # 4. Automatic differentiation (how neural networks learn!)
    # Suppose y = x^2 + 3*x, and we want the derivative dy/dx at x = 2.0
    x = torch.tensor(2.0, requires_grad=True, device=device)
    y = x**2 + 3 * x
    y.backward()  # Computes dy/dx = 2*x + 3 = 2*(2) + 3 = 7.0

    print(f"\nAutograd test at x = {x.item()}:")
    print(f"y = x^2 + 3x = {y.item()}")
    print(f"dy/dx (x.grad) = {x.grad.item()}")


if __name__ == "__main__":
    main()

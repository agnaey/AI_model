"""Lesson 2 (Phase 2): Python OOP & Math for AI.

Covers:
1. Python OOP: classes, dataclasses, inheritance, dunder methods (__repr__, __matmul__).
2. NumPy vectors & matrices, dot products, matrix multiplication.
3. Pandas data processing: DataFrames, filtering, groupby, missing value handling.
4. Probability & Statistics: mean, variance, std, conditional/Bayes probability.
5. Derivatives & Calculus: numerical finite differences + gradient descent optimization.
6. Linear Algebra: transpose, determinant, inverse, norms, solving Ax = b, eigenvalues.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd


@dataclass
class BaseLayer:
    """Base class demonstrating OOP and inheritance for AI components."""

    name: str

    def forward(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError("Subclasses must implement forward().")


class LinearTransform(BaseLayer):
    """A simple linear layer y = x @ W + b implemented with NumPy."""

    def __init__(self, name: str, weights: np.ndarray, bias: np.ndarray) -> None:
        super().__init__(name=name)
        self.weights = weights
        self.bias = bias

    def forward(self, x: np.ndarray) -> np.ndarray:
        return x @ self.weights + self.bias

    def __repr__(self) -> str:
        return f"LinearTransform(name={self.name!r}, shape={self.weights.shape})"


def numpy_vectors_and_matrices() -> dict[str, object]:
    """Demonstrate NumPy vector dot products and matrix multiplication."""
    v1 = np.array([1.0, 2.0, 3.0])
    v2 = np.array([4.0, 5.0, 6.0])
    dot_product = float(np.dot(v1, v2))  # 1*4 + 2*5 + 3*6 = 32.0

    a = np.array([[1.0, 2.0], [3.0, 4.0]])
    b = np.array([[2.0, 0.0], [1.0, 2.0]])
    matmul_result = a @ b

    layer = LinearTransform(
        name="dense_1",
        weights=np.array([[0.5, -0.5], [1.0, 0.25]]),
        bias=np.array([0.1, -0.2]),
    )
    layer_out = layer.forward(np.array([[2.0, 4.0]]))

    return {
        "dot_product": dot_product,
        "matmul_result": matmul_result,
        "layer_repr": repr(layer),
        "layer_out": layer_out,
    }


def pandas_data_processing() -> dict[str, object]:
    """Demonstrate Pandas DataFrame cleaning, filtering, and aggregation."""
    df = pd.DataFrame(
        {
            "topic": ["math", "python", "ml", "math", "python", "ml"],
            "hours": [2.0, 3.5, np.nan, 4.0, 2.5, 5.0],
            "score": [85, 92, 88, 90, 95, 91],
        }
    )
    df_clean = df.copy()
    df_clean["hours"] = df_clean["hours"].fillna(df_clean["hours"].mean())
    high_scores = df_clean[df_clean["score"] >= 90]
    grouped = df_clean.groupby("topic")[["hours", "score"]].mean()

    return {
        "row_count": len(df_clean),
        "missing_after_fill": int(df_clean["hours"].isna().sum()),
        "high_score_count": len(high_scores),
        "grouped_means": grouped.to_dict(),
    }


def probability_and_statistics() -> dict[str, float]:
    """Demonstrate descriptive statistics and Bayes' theorem."""
    rng = np.random.default_rng(42)
    samples = rng.normal(loc=10.0, scale=2.0, size=1000)

    mean_val = float(np.mean(samples))
    var_val = float(np.var(samples))
    std_val = float(np.std(samples))

    # Bayes' theorem: P(A|B) = P(B|A) * P(A) / P(B)
    p_disease = 0.01
    p_pos_given_disease = 0.95
    p_pos_given_healthy = 0.05
    p_pos = p_pos_given_disease * p_disease + p_pos_given_healthy * (1.0 - p_disease)
    p_disease_given_pos = (p_pos_given_disease * p_disease) / p_pos

    return {
        "mean": mean_val,
        "variance": var_val,
        "std": std_val,
        "bayes_posterior": p_disease_given_pos,
    }


def numerical_derivative(fn: Callable[[float], float], x: float, h: float = 1e-6) -> float:
    """Central difference approximation of f'(x)."""
    return (fn(x + h) - fn(x - h)) / (2.0 * h)


def calculus_and_gradient_descent() -> dict[str, float]:
    """Minimize f(x) = (x - 3)^2 + 2 using gradient descent."""
    fn = lambda x: (x - 3.0) ** 2 + 2.0
    x = -5.0
    lr = 0.1
    for _ in range(100):
        grad = numerical_derivative(fn, x)
        x -= lr * grad
    return {
        "optimal_x": x,
        "min_value": fn(x),
        "grad_at_optimum": numerical_derivative(fn, x),
    }


def linear_algebra_ops() -> dict[str, object]:
    """Demonstrate transpose, inverse, solving Ax=b, and eigenvalues."""
    a = np.array([[4.0, 2.0], [1.0, 3.0]])
    b = np.array([10.0, 5.0])

    x_sol = np.linalg.solve(a, b)
    det_a = float(np.linalg.det(a))
    inv_a = np.linalg.inv(a)
    eigenvalues, _ = np.linalg.eig(a)

    return {
        "transpose": a.T,
        "determinant": det_a,
        "inverse": inv_a,
        "solution_x": x_sol,
        "eigenvalues": eigenvalues,
    }


def run_lesson() -> dict[str, object]:
    """Run all Phase 2 demonstrations and return structured results."""
    return {
        "numpy": numpy_vectors_and_matrices(),
        "pandas": pandas_data_processing(),
        "probability": probability_and_statistics(),
        "calculus": calculus_and_gradient_descent(),
        "linalg": linear_algebra_ops(),
    }


def main() -> None:
    results = run_lesson()
    print("=== Lesson 2: Python OOP & Math for AI ===")
    print("Dot product:", results["numpy"]["dot_product"])
    print("Layer output:", results["numpy"]["layer_out"])
    print("Pandas missing after fill:", results["pandas"]["missing_after_fill"])
    print("Sample mean / std:", round(results["probability"]["mean"], 3), round(results["probability"]["std"], 3))
    print("Bayes P(Disease|Pos):", round(results["probability"]["bayes_posterior"], 4))
    print("Gradient descent optimal x:", round(results["calculus"]["optimal_x"], 6))
    print("Linear system Ax=b solution:", results["linalg"]["solution_x"])


if __name__ == "__main__":
    main()

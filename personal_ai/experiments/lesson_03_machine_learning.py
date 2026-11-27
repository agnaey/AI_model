"""Lesson 3 (Phase 3): Machine Learning with scikit-learn (100% local datasets).

Covers:
1. Train/test split.
2. Linear Regression (MSE, R2).
3. Logistic Regression & Classification metrics (Accuracy, Precision, Recall, F1).
4. Decision Tree Classifier.
5. Overfitting vs. Underfitting analysis across Decision Tree depths.
"""

from __future__ import annotations

import numpy as np
from sklearn.datasets import make_classification, make_regression
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


def linear_regression_demo(random_state: int = 42) -> dict[str, float]:
    """Fit LinearRegression on synthetic local regression data."""
    x, y = make_regression(
        n_samples=200, n_features=3, noise=5.0, random_state=random_state
    )
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=random_state
    )
    model = LinearRegression()
    model.fit(x_train, y_train)
    preds = model.predict(x_test)

    return {
        "mse": float(mean_squared_error(y_test, preds)),
        "r2": float(r2_score(y_test, preds)),
    }


def classification_demo(random_state: int = 42) -> dict[str, dict[str, float]]:
    """Compare LogisticRegression and DecisionTreeClassifier on local data."""
    x, y = make_classification(
        n_samples=300,
        n_features=6,
        n_informative=4,
        n_redundant=1,
        random_state=random_state,
    )
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=random_state
    )

    log_reg = LogisticRegression(max_iter=500, random_state=random_state)
    log_reg.fit(x_train, y_train)
    lr_preds = log_reg.predict(x_test)

    tree = DecisionTreeClassifier(max_depth=4, random_state=random_state)
    tree.fit(x_train, y_train)
    tree_preds = tree.predict(x_test)

    return {
        "logistic_regression": {
            "accuracy": float(accuracy_score(y_test, lr_preds)),
            "precision": float(precision_score(y_test, lr_preds)),
            "recall": float(recall_score(y_test, lr_preds)),
            "f1": float(f1_score(y_test, lr_preds)),
        },
        "decision_tree": {
            "accuracy": float(accuracy_score(y_test, tree_preds)),
            "precision": float(precision_score(y_test, tree_preds)),
            "recall": float(recall_score(y_test, tree_preds)),
            "f1": float(f1_score(y_test, tree_preds)),
        },
    }


def overfitting_underfitting_demo(random_state: int = 42) -> list[dict[str, float]]:
    """Show how tree depth affects train vs. test accuracy (underfit -> good -> overfit)."""
    x, y = make_classification(
        n_samples=300,
        n_features=10,
        n_informative=4,
        flip_y=0.15,
        random_state=random_state,
    )
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.3, random_state=random_state
    )

    results: list[dict[str, float]] = []
    for depth in [1, 3, 5, 15]:
        clf = DecisionTreeClassifier(max_depth=depth, random_state=random_state)
        clf.fit(x_train, y_train)
        train_acc = float(accuracy_score(y_train, clf.predict(x_train)))
        test_acc = float(accuracy_score(y_test, clf.predict(x_test)))
        results.append(
            {
                "max_depth": float(depth),
                "train_acc": train_acc,
                "test_acc": test_acc,
                "gap": train_acc - test_acc,
            }
        )
    return results


def run_lesson() -> dict[str, object]:
    """Run all Phase 3 ML demonstrations."""
    return {
        "linear_regression": linear_regression_demo(),
        "classification": classification_demo(),
        "overfitting_analysis": overfitting_underfitting_demo(),
    }


def main() -> None:
    results = run_lesson()
    print("=== Lesson 3: Machine Learning (scikit-learn) ===")
    print("Linear Regression R2:", round(results["linear_regression"]["r2"], 4))
    print("Logistic Regression:", results["classification"]["logistic_regression"])
    print("Decision Tree:", results["classification"]["decision_tree"])
    print("Overfitting analysis (depth -> train/test acc):")
    for row in results["overfitting_analysis"]:
        print(
            f"  depth={int(row['max_depth']):2d} | train={row['train_acc']:.3f} | test={row['test_acc']:.3f}"
        )


if __name__ == "__main__":
    main()

"""Tests for Phase 1-4 lesson scripts in personal_ai/experiments/."""

from __future__ import annotations

import pytest

from personal_ai.experiments import (
    lesson_01_first_tensor,
    lesson_02_python_oop_and_math,
    lesson_03_machine_learning,
    lesson_04_neural_network_scratch,
)


def test_lesson_01_runs() -> None:
    lesson_01_first_tensor.main()


def test_lesson_02_python_oop_and_math() -> None:
    res = lesson_02_python_oop_and_math.run_lesson()
    assert res["numpy"]["dot_product"] == pytest.approx(32.0)
    assert res["pandas"]["missing_after_fill"] == 0
    assert 0.0 < res["probability"]["bayes_posterior"] < 1.0
    assert res["calculus"]["optimal_x"] == pytest.approx(3.0, abs=1e-2)
    assert res["linalg"]["solution_x"][0] == pytest.approx(2.0, abs=1e-4)
    assert res["linalg"]["solution_x"][1] == pytest.approx(1.0, abs=1e-4)


def test_lesson_03_machine_learning() -> None:
    res = lesson_03_machine_learning.run_lesson()
    assert res["linear_regression"]["r2"] > 0.8
    assert res["classification"]["logistic_regression"]["accuracy"] > 0.7
    assert res["classification"]["decision_tree"]["accuracy"] > 0.7
    depths = res["overfitting_analysis"]
    assert len(depths) == 4
    assert depths[-1]["train_acc"] >= depths[0]["train_acc"]


def test_lesson_04_neural_network_scratch() -> None:
    res = lesson_04_neural_network_scratch.run_lesson()
    assert res["final_loss"] < res["initial_loss"]
    assert res["accuracy"] >= 0.9
    assert res["reloaded_accuracy"] == pytest.approx(res["accuracy"])

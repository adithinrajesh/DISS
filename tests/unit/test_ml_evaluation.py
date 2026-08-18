import numpy as np
import pytest

from investment_sim.ml.evaluate import (
    choose_f1_threshold,
    evaluate_probabilities,
)


def test_choose_f1_threshold_returns_valid_threshold() -> None:
    y_true = np.array([0, 0, 0, 1, 1])
    probabilities = np.array(
        [0.05, 0.10, 0.20, 0.70, 0.90]
    )

    threshold = choose_f1_threshold(
        y_true,
        probabilities,
    )

    assert 0.0 < threshold < 1.0


def test_evaluate_probabilities() -> None:
    y_true = np.array([0, 0, 1, 1])
    probabilities = np.array(
        [0.10, 0.20, 0.80, 0.90]
    )

    metrics = evaluate_probabilities(
        y_true,
        probabilities,
        threshold=0.5,
    )

    assert metrics.roc_auc == pytest.approx(1.0)
    assert metrics.pr_auc == pytest.approx(1.0)
    assert metrics.precision == pytest.approx(1.0)
    assert metrics.recall == pytest.approx(1.0)
    assert metrics.f1 == pytest.approx(1.0)
    assert metrics.true_negative == 2
    assert metrics.true_positive == 2
    assert metrics.false_positive == 0
    assert metrics.false_negative == 0
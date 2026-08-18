from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass
class ClassificationMetrics:
    threshold: float
    roc_auc: float
    pr_auc: float
    precision: float
    recall: float
    f1: float
    brier_score: float
    true_negative: int
    false_positive: int
    false_negative: int
    true_positive: int

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def choose_f1_threshold(
    y_true: pd.Series | np.ndarray,
    probabilities: pd.Series | np.ndarray,
    *,
    thresholds: np.ndarray | None = None,
) -> float:
    y_array = np.asarray(y_true)
    probability_array = np.asarray(probabilities)

    if thresholds is None:
        thresholds = np.linspace(0.01, 0.99, 99)

    best_threshold = 0.5
    best_f1 = -1.0

    for threshold in thresholds:
        predictions = (probability_array >= threshold).astype(int)

        score = f1_score(
            y_array,
            predictions,
            zero_division=0,
        )

        if score > best_f1:
            best_f1 = score
            best_threshold = float(threshold)

    return best_threshold


def evaluate_probabilities(
    y_true: pd.Series | np.ndarray,
    probabilities: pd.Series | np.ndarray,
    *,
    threshold: float,
) -> ClassificationMetrics:
    y_array = np.asarray(y_true)
    probability_array = np.asarray(probabilities)

    predictions = (
        probability_array >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_array,
        predictions,
        labels=[0, 1],
    ).ravel()

    return ClassificationMetrics(
        threshold=float(threshold),
        roc_auc=float(
            roc_auc_score(
                y_array,
                probability_array,
            )
        ),
        pr_auc=float(
            average_precision_score(
                y_array,
                probability_array,
            )
        ),
        precision=float(
            precision_score(
                y_array,
                predictions,
                zero_division=0,
            )
        ),
        recall=float(
            recall_score(
                y_array,
                predictions,
                zero_division=0,
            )
        ),
        f1=float(
            f1_score(
                y_array,
                predictions,
                zero_division=0,
            )
        ),
        brier_score=float(
            brier_score_loss(
                y_array,
                probability_array,
            )
        ),
        true_negative=int(tn),
        false_positive=int(fp),
        false_negative=int(fn),
        true_positive=int(tp),
    )
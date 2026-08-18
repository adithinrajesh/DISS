from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import shap

from investment_sim.ml.dataset import FEATURE_COLUMNS
from investment_sim.ml.train import TrainedXGBoostModel


@dataclass
class LocalFeatureDriver:
    feature: str
    feature_value: float
    shap_value: float
    direction: str


def explain_xgboost(
    trained_model: TrainedXGBoostModel,
    df: pd.DataFrame,
) -> shap.Explanation:
    x = df[FEATURE_COLUMNS].copy()

    x_processed = trained_model.preprocessor.transform(x)

    explainer = shap.TreeExplainer(
        trained_model.model
    )

    return explainer(x_processed)


def global_feature_importance(
    explanation: shap.Explanation,
) -> pd.DataFrame:
    mean_absolute_shap = np.abs(
        explanation.values
    ).mean(axis=0)

    return (
        pd.DataFrame(
            {
                "feature": FEATURE_COLUMNS,
                "mean_absolute_shap": mean_absolute_shap,
            }
        )
        .sort_values(
            "mean_absolute_shap",
            ascending=False,
        )
        .reset_index(drop=True)
    )


def local_feature_drivers(
    explanation: shap.Explanation,
    *,
    row_number: int = 0,
    top_k: int = 5,
) -> list[LocalFeatureDriver]:
    values = explanation.values[row_number]
    feature_values = explanation.data[row_number]

    order = np.argsort(
        np.abs(values)
    )[::-1][:top_k]

    drivers = []

    for index in order:
        shap_value = float(values[index])

        drivers.append(
            LocalFeatureDriver(
                feature=FEATURE_COLUMNS[index],
                feature_value=float(feature_values[index]),
                shap_value=shap_value,
                direction=(
                    "increases_risk"
                    if shap_value > 0
                    else "decreases_risk"
                ),
            )
        )

    return drivers
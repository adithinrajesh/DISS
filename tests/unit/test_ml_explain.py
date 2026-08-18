import pandas as pd

from investment_sim.ml.dataset import FEATURE_COLUMNS
from investment_sim.ml.explain import (
    global_feature_importance,
    local_feature_drivers,
)
from investment_sim.ml.train import (
    predict_xgboost_probabilities,
    train_xgboost,
)


def _example_dataframe() -> pd.DataFrame:
    rows = []

    for index in range(200):
        distressed = int(index % 5 == 0)

        row = {
            "main_label": distressed,
        }

        for feature_index, column in enumerate(
            FEATURE_COLUMNS
        ):
            base_value = float(
                index + feature_index
            )

            row[column] = (
                base_value + 20.0
                if distressed
                else base_value
            )

        rows.append(row)

    return pd.DataFrame(rows)


def test_xgboost_prediction_remains_available() -> None:
    df = _example_dataframe()

    train_df = df.iloc[:150].copy()
    validation_df = df.iloc[150:].copy()

    trained = train_xgboost(
        train_df,
        validation_df,
    )

    probabilities = predict_xgboost_probabilities(
        trained,
        validation_df,
    )

    assert len(probabilities) == len(validation_df)


def test_global_and_local_explanations() -> None:
    from investment_sim.ml.explain import explain_xgboost

    df = _example_dataframe()

    train_df = df.iloc[:150].copy()
    validation_df = df.iloc[150:].copy()

    trained = train_xgboost(
        train_df,
        validation_df,
    )

    explanation = explain_xgboost(
        trained,
        validation_df.iloc[:10],
    )

    importance = global_feature_importance(
        explanation
    )

    drivers = local_feature_drivers(
        explanation,
        row_number=0,
        top_k=3,
    )

    assert len(importance) == len(FEATURE_COLUMNS)
    assert len(drivers) == 3

    assert set(
        driver.direction for driver in drivers
    ).issubset(
        {
            "increases_risk",
            "decreases_risk",
        }
    )
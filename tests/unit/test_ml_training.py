import pandas as pd

from investment_sim.ml.dataset import FEATURE_COLUMNS
from investment_sim.ml.train import (
    get_logistic_coefficients,
    predict_probabilities,
    train_logistic_regression,
)


def _training_dataframe() -> pd.DataFrame:
    rows = []

    for index in range(100):
        distressed = int(index % 5 == 0)

        row = {
            "main_label": distressed,
        }

        for feature_index, column in enumerate(
            FEATURE_COLUMNS
        ):
            row[column] = (
                float(index + feature_index)
                if not distressed
                else float(index + feature_index + 20)
            )

        rows.append(row)

    return pd.DataFrame(rows)


def test_logistic_training_and_prediction() -> None:
    df = _training_dataframe()

    trained = train_logistic_regression(df)

    probabilities = predict_probabilities(
        trained,
        df,
    )

    assert len(probabilities) == len(df)
    assert probabilities.between(0.0, 1.0).all()


def test_logistic_coefficients_are_available() -> None:
    df = _training_dataframe()

    trained = train_logistic_regression(df)

    coefficients = get_logistic_coefficients(
        trained
    )

    assert len(coefficients) == len(FEATURE_COLUMNS)
    assert set(coefficients["feature"]) == set(
        FEATURE_COLUMNS
    )
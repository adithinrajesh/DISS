import numpy as np
import pandas as pd
import pytest

from investment_sim.ml.preprocessing import FinancialPreprocessor


def test_preprocessor_imputes_missing_values() -> None:
    train = pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0],
            "b": [10.0, np.nan, 30.0],
        }
    )

    preprocessor = FinancialPreprocessor()

    transformed = preprocessor.fit_transform(train)

    assert transformed.isna().sum().sum() == 0
    assert transformed.loc[1, "b"] == pytest.approx(20.0)


def test_preprocessor_replaces_infinite_values() -> None:
    train = pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0],
            "b": [10.0, np.inf, 30.0],
        }
    )

    preprocessor = FinancialPreprocessor()

    transformed = preprocessor.fit_transform(train)

    assert np.isfinite(transformed.to_numpy()).all()


def test_preprocessor_clips_extreme_values() -> None:
    train = pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0, 1000.0],
        }
    )

    preprocessor = FinancialPreprocessor(
        lower_quantile=0.0,
        upper_quantile=0.75,
    )

    transformed = preprocessor.fit_transform(train)

    assert transformed["a"].max() < 1000.0


def test_scaled_preprocessor_standardises_training_data() -> None:
    train = pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0, 4.0],
            "b": [10.0, 20.0, 30.0, 40.0],
        }
    )

    preprocessor = FinancialPreprocessor(
        lower_quantile=0.0,
        upper_quantile=1.0,
        scale=True,
    )

    transformed = preprocessor.fit_transform(train)

    assert transformed["a"].mean() == pytest.approx(0.0, abs=1e-8)
    assert transformed["b"].mean() == pytest.approx(0.0, abs=1e-8)


def test_transform_before_fit_raises_error() -> None:
    preprocessor = FinancialPreprocessor()

    with pytest.raises(
        RuntimeError,
        match="must be fitted",
    ):
        preprocessor.transform(
            pd.DataFrame({"a": [1.0]})
        )
from pathlib import Path

import pandas as pd
import pytest

from investment_sim.ml.dataset import (
    COUNTRY_COLUMN,
    FEATURE_COLUMNS,
    GROUP_COLUMN,
    TARGET_COLUMN,
    YEAR_COLUMN,
    load_v4finbench,
    split_features_and_target,
)


def _build_test_dataframe() -> pd.DataFrame:
    data = {
        GROUP_COLUMN: ["company_a", "company_b"],
        COUNTRY_COLUMN: [0, 1],
        YEAR_COLUMN: [2020, 2021],
        TARGET_COLUMN: [0, 1],
    }

    for column in FEATURE_COLUMNS:
        data[column] = [0.1, 0.2]

    return pd.DataFrame(data)


def test_load_v4finbench(tmp_path: Path) -> None:
    df = _build_test_dataframe()

    path = tmp_path / "v4finbench.parquet"
    df.to_parquet(path, index=False)

    loaded = load_v4finbench(path)

    assert len(loaded) == 2
    assert TARGET_COLUMN in loaded.columns
    assert GROUP_COLUMN in loaded.columns
    assert set(loaded[TARGET_COLUMN]) == {0, 1}


def test_split_features_and_target() -> None:
    df = _build_test_dataframe()

    x, y = split_features_and_target(df)

    assert list(x.columns) == FEATURE_COLUMNS
    assert y.tolist() == [0, 1]


def test_invalid_target_raises_error(
    tmp_path: Path,
) -> None:
    df = _build_test_dataframe()
    df[TARGET_COLUMN] = [0, 2]

    path = tmp_path / "v4finbench.parquet"
    df.to_parquet(path, index=False)

    with pytest.raises(
        ValueError,
        match="Unexpected target values",
    ):
        load_v4finbench(path)
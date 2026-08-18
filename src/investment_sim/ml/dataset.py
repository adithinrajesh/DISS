from __future__ import annotations

from pathlib import Path

import pandas as pd


FEATURE_COLUMNS = [
    "Current_assets/short_term_liabilities",
    "Working_capital/total_assets",
    "Net_profit/total_assets",
    "EBIT/total_assets",
    "Net_profit/total_operating_revenue",
    "EBIT/total_operating_revenue",
    "Total_liabilities/total_assets",
    "Operating_revenue_growth",
]

TARGET_COLUMN = "main_label"
GROUP_COLUMN = "company"
COUNTRY_COLUMN = "country"
YEAR_COLUMN = "year"


def load_v4finbench(
    path: str | Path,
) -> pd.DataFrame:
    dataset_path = Path(path)

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"V4FinBench dataset not found: {dataset_path}"
        )

    required_columns = [
        GROUP_COLUMN,
        COUNTRY_COLUMN,
        YEAR_COLUMN,
        *FEATURE_COLUMNS,
        TARGET_COLUMN,
    ]

    df = pd.read_parquet(
        dataset_path,
        columns=required_columns,
    )

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: "
            + ", ".join(missing_columns)
        )

    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)

    invalid_targets = set(df[TARGET_COLUMN].unique()) - {0, 1}
    if invalid_targets:
        raise ValueError(
            f"Unexpected target values: {sorted(invalid_targets)}"
        )

    return df


def split_features_and_target(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    x = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(int).copy()

    return x, y
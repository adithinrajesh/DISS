from __future__ import annotations

from pathlib import Path

import pandas as pd


DATA_PATH = Path("data/ml/raw/company_years_h2.parquet")

FEATURE_COLUMNS = [
    "Current_assets/short_term_liabilities",
    "Working_capital/total_assets",
    "Net_profit/total_assets",
    "EBIT/total_assets",
    "Net_profit/total_operating_revenue",
    "EBIT/total_operating_revenue",
    "Total_liabilities/total_assets",
    "Cash_flow/sales",
    "Operating_revenue_growth",
]

TARGET_COLUMN = "main_label"


def main() -> None:
    df = pd.read_parquet(
        DATA_PATH,
        columns=["company", "country", "year", *FEATURE_COLUMNS, TARGET_COLUMN],
    )

    print("Shape:", df.shape)

    print("\nTarget counts:")
    print(df[TARGET_COLUMN].value_counts(dropna=False))

    print("\nTarget proportions:")
    print(df[TARGET_COLUMN].value_counts(normalize=True, dropna=False))

    print("\nMissing values:")
    print(df[FEATURE_COLUMNS].isna().sum().sort_values(ascending=False))

    print("\nFeature summary:")
    print(df[FEATURE_COLUMNS].describe().T)

    print("\nCompanies:", df["company"].nunique())
    print("Countries:")
    print(df["country"].value_counts())


if __name__ == "__main__":
    main()
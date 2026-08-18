from __future__ import annotations

from pathlib import Path

import pandas as pd

from investment_sim.ml.dataset import (
    GROUP_COLUMN,
    TARGET_COLUMN,
    YEAR_COLUMN,
)

DATA_PATH = Path("data/ml/raw/company_years_h2.parquet")


def main() -> None:
    df = pd.read_parquet(
        DATA_PATH,
        columns=[
            GROUP_COLUMN,
            YEAR_COLUMN,
            TARGET_COLUMN,
            "country",
            "industry",
            "emis_id",
            "num",
        ],
    )

    duplicate_mask = df.duplicated(
        subset=[GROUP_COLUMN, YEAR_COLUMN],
        keep=False,
    )

    duplicates = (
        df.loc[duplicate_mask]
        .sort_values([GROUP_COLUMN, YEAR_COLUMN])
    )

    print("Duplicate company-year rows:", len(duplicates))
    print(
        "Duplicate company-year pairs:",
        duplicates[[GROUP_COLUMN, YEAR_COLUMN]]
        .drop_duplicates()
        .shape[0],
    )

    print("\nExample duplicate records:")
    print(duplicates.head(30).to_string(index=False))

    conflicting_labels = (
        duplicates.groupby([GROUP_COLUMN, YEAR_COLUMN])[TARGET_COLUMN]
        .nunique()
        .gt(1)
    )

    print(
        "\nDuplicate pairs with conflicting labels:",
        int(conflicting_labels.sum()),
    )

    print("\n2020 label distribution:")
    print(
        df.loc[df[YEAR_COLUMN] == 2020, TARGET_COLUMN]
        .value_counts(dropna=False)
    )


if __name__ == "__main__":
    main()
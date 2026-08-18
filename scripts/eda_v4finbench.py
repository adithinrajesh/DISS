from __future__ import annotations

import json
from pathlib import Path

from investment_sim.ml.dataset import (
    COUNTRY_COLUMN,
    FEATURE_COLUMNS,
    GROUP_COLUMN,
    TARGET_COLUMN,
    YEAR_COLUMN,
    load_v4finbench,
)

DATA_PATH = Path("data/ml/raw/company_years_h2.parquet")
OUTPUT_DIR = Path("evaluation/ml/eda")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_v4finbench(DATA_PATH)

    summary = {
        "rows": len(df),
        "unique_companies": int(df[GROUP_COLUMN].nunique()),
        "years": sorted(int(year) for year in df[YEAR_COLUMN].dropna().unique()),
        "positive_count": int(df[TARGET_COLUMN].sum()),
        "negative_count": int((df[TARGET_COLUMN] == 0).sum()),
        "positive_rate": float(df[TARGET_COLUMN].mean()),
    }

    with (OUTPUT_DIR / "dataset_summary.json").open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(summary, handle, indent=2)

    missingness = (
        df[FEATURE_COLUMNS]
        .isna()
        .sum()
        .rename("missing_count")
        .to_frame()
    )
    missingness["missing_rate"] = (
        missingness["missing_count"] / len(df)
    )
    missingness.to_csv(
        OUTPUT_DIR / "missingness.csv"
    )

    feature_summary = (
        df[FEATURE_COLUMNS]
        .describe(
            percentiles=[
                0.005,
                0.01,
                0.05,
                0.25,
                0.50,
                0.75,
                0.95,
                0.99,
                0.995,
            ]
        )
        .T
    )
    feature_summary.to_csv(
        OUTPUT_DIR / "feature_summary.csv"
    )

    class_distribution = (
        df[TARGET_COLUMN]
        .value_counts(dropna=False)
        .rename_axis("label")
        .rename("count")
        .to_frame()
    )
    class_distribution["proportion"] = (
        class_distribution["count"] / len(df)
    )
    class_distribution.to_csv(
        OUTPUT_DIR / "class_distribution.csv"
    )

    yearly_distribution = (
        df.groupby(YEAR_COLUMN)[TARGET_COLUMN]
        .agg(
            observations="size",
            distressed="sum",
            distress_rate="mean",
        )
        .reset_index()
    )
    yearly_distribution.to_csv(
        OUTPUT_DIR / "yearly_distribution.csv",
        index=False,
    )

    country_distribution = (
        df.groupby(COUNTRY_COLUMN)[TARGET_COLUMN]
        .agg(
            observations="size",
            distressed="sum",
            distress_rate="mean",
        )
        .reset_index()
    )
    country_distribution.to_csv(
        OUTPUT_DIR / "country_distribution.csv",
        index=False,
    )

    company_observations = (
        df.groupby(GROUP_COLUMN)
        .size()
        .rename("observations")
        .describe()
        .to_dict()
    )

    with (OUTPUT_DIR / "company_observation_summary.json").open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            {
                key: float(value)
                for key, value in company_observations.items()
            },
            handle,
            indent=2,
        )

    duplicate_company_years = int(
        df.duplicated(
            subset=[GROUP_COLUMN, YEAR_COLUMN],
            keep=False,
        ).sum()
    )

    with (OUTPUT_DIR / "data_quality.json").open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            {
                "duplicate_company_year_rows": duplicate_company_years,
            },
            handle,
            indent=2,
        )

    print("EDA complete.")
    print(f"Outputs written to: {OUTPUT_DIR}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
from __future__ import annotations

from pathlib import Path

import pandas as pd

from investment_sim.ml.dataset import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    load_v4finbench,
)
from investment_sim.ml.explain import (
    explain_xgboost,
    global_feature_importance,
    local_feature_drivers,
)
from investment_sim.ml.splits import (
    assign_grouped_folds,
    get_fold_partitions,
)
from investment_sim.ml.train import (
    predict_xgboost_probabilities,
    train_xgboost,
)

DATA_PATH = Path("data/ml/raw/company_years_h2.parquet")
OUTPUT_DIR = Path("evaluation/ml/explainability")
SAMPLE_SIZE = 5000
TOP_LOCAL_EXAMPLES = 20


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_v4finbench(DATA_PATH)
    folds = assign_grouped_folds(df)

    train_df, validation_df, test_df = get_fold_partitions(
        df,
        folds,
        fold=0,
    )

    trained_model = train_xgboost(
        train_df,
        validation_df,
    )

    sample = test_df.sample(
        n=min(SAMPLE_SIZE, len(test_df)),
        random_state=42,
    ).copy()

    probabilities = predict_xgboost_probabilities(
        trained_model,
        sample,
    )

    sample["raw_distress_score"] = probabilities

    explanation = explain_xgboost(
        trained_model,
        sample,
    )

    importance = global_feature_importance(
        explanation
    )

    importance.to_csv(
        OUTPUT_DIR / "global_feature_importance.csv",
        index=False,
    )

    high_risk_rows = (
        sample.sort_values(
            "raw_distress_score",
            ascending=False,
        )
        .head(TOP_LOCAL_EXAMPLES)
        .copy()
    )

    local_rows = []

    for position, (row_index, row) in enumerate(
        high_risk_rows.iterrows()
    ):
        sample_position = sample.index.get_loc(row_index)

        drivers = local_feature_drivers(
            explanation,
            row_number=sample_position,
            top_k=5,
        )

        for rank, driver in enumerate(
            drivers,
            start=1,
        ):
            local_rows.append(
                {
                    "row_index": int(row_index),
                    "actual_label": int(row[TARGET_COLUMN]),
                    "raw_distress_score": float(
                        row["raw_distress_score"]
                    ),
                    "driver_rank": rank,
                    "feature": driver.feature,
                    "feature_value": driver.feature_value,
                    "shap_value": driver.shap_value,
                    "direction": driver.direction,
                }
            )

    pd.DataFrame(local_rows).to_csv(
        OUTPUT_DIR / "local_high_risk_examples.csv",
        index=False,
    )

    sample[
        [
            TARGET_COLUMN,
            "raw_distress_score",
            *FEATURE_COLUMNS,
        ]
    ].to_csv(
        OUTPUT_DIR / "explained_sample.csv",
        index=False,
    )

    print("\nGlobal feature importance:")
    print(
        importance.to_string(
            index=False
        )
    )

    print(
        f"\nSaved explainability outputs to: {OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()
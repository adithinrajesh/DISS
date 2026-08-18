from __future__ import annotations

import json
from pathlib import Path

from investment_sim.ml.dataset import (
    TARGET_COLUMN,
    load_v4finbench,
)
from investment_sim.ml.evaluate import (
    choose_f1_threshold,
    evaluate_probabilities,
)
from investment_sim.ml.splits import (
    assign_grouped_folds,
    get_fold_partitions,
)
from investment_sim.ml.train import (
    get_logistic_coefficients,
    predict_probabilities,
    train_logistic_regression,
)

DATA_PATH = Path("data/ml/raw/company_years_h2.parquet")
OUTPUT_DIR = Path("evaluation/ml/logistic_baseline")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_v4finbench(DATA_PATH)

    folds = assign_grouped_folds(df)

    train_df, validation_df, test_df = get_fold_partitions(
        df,
        folds,
        fold=0,
    )

    print("Train rows:", len(train_df))
    print("Validation rows:", len(validation_df))
    print("Test rows:", len(test_df))

    print(
        "Train positive rate:",
        train_df[TARGET_COLUMN].mean(),
    )
    print(
        "Validation positive rate:",
        validation_df[TARGET_COLUMN].mean(),
    )
    print(
        "Test positive rate:",
        test_df[TARGET_COLUMN].mean(),
    )

    trained_model = train_logistic_regression(
        train_df
    )

    validation_probabilities = predict_probabilities(
        trained_model,
        validation_df,
    )

    threshold = choose_f1_threshold(
        validation_df[TARGET_COLUMN],
        validation_probabilities,
    )

    validation_metrics = evaluate_probabilities(
        validation_df[TARGET_COLUMN],
        validation_probabilities,
        threshold=threshold,
    )

    test_probabilities = predict_probabilities(
        trained_model,
        test_df,
    )

    test_metrics = evaluate_probabilities(
        test_df[TARGET_COLUMN],
        test_probabilities,
        threshold=threshold,
    )

    coefficients = get_logistic_coefficients(
        trained_model
    )

    with (
        OUTPUT_DIR / "validation_metrics.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            validation_metrics.to_dict(),
            handle,
            indent=2,
        )

    with (
        OUTPUT_DIR / "test_metrics.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            test_metrics.to_dict(),
            handle,
            indent=2,
        )

    coefficients.to_csv(
        OUTPUT_DIR / "coefficients.csv",
        index=False,
    )

    print("\nSelected threshold:")
    print(threshold)

    print("\nValidation metrics:")
    print(
        json.dumps(
            validation_metrics.to_dict(),
            indent=2,
        )
    )

    print("\nTest metrics:")
    print(
        json.dumps(
            test_metrics.to_dict(),
            indent=2,
        )
    )

    print("\nTop coefficients:")
    print(
        coefficients.head(10).to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()
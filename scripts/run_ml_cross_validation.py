from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from investment_sim.ml.dataset import TARGET_COLUMN, load_v4finbench
from investment_sim.ml.evaluate import choose_f1_threshold, evaluate_probabilities
from investment_sim.ml.splits import assign_grouped_folds, get_fold_partitions
from investment_sim.ml.train import (
    predict_probabilities,
    predict_xgboost_probabilities,
    train_logistic_regression,
    train_xgboost,
)


DATA_PATH = Path("data/ml/raw/company_years_h2.parquet")
OUTPUT_DIR = Path("evaluation/ml/cross_validation")
N_FOLDS = 5


def evaluate_logistic(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, float | int]:
    trained = train_logistic_regression(train_df)

    validation_probabilities = predict_probabilities(
        trained,
        validation_df,
    )

    threshold = choose_f1_threshold(
        validation_df[TARGET_COLUMN],
        validation_probabilities,
    )

    test_probabilities = predict_probabilities(
        trained,
        test_df,
    )

    metrics = evaluate_probabilities(
        test_df[TARGET_COLUMN],
        test_probabilities,
        threshold=threshold,
    )

    return metrics.to_dict()


def evaluate_xgboost(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, float | int]:
    trained = train_xgboost(
        train_df,
        validation_df,
    )

    validation_probabilities = predict_xgboost_probabilities(
        trained,
        validation_df,
    )

    threshold = choose_f1_threshold(
        validation_df[TARGET_COLUMN],
        validation_probabilities,
    )

    test_probabilities = predict_xgboost_probabilities(
        trained,
        test_df,
    )

    metrics = evaluate_probabilities(
        test_df[TARGET_COLUMN],
        test_probabilities,
        threshold=threshold,
    )

    result = metrics.to_dict()
    result["best_iteration"] = int(
        trained.model.best_iteration
    )

    return result


def summarise_results(
    results: pd.DataFrame,
) -> pd.DataFrame:
    metric_columns = [
        "roc_auc",
        "pr_auc",
        "precision",
        "recall",
        "f1",
        "brier_score",
    ]

    rows = []

    for model_name, group in results.groupby("model"):
        for metric in metric_columns:
            rows.append(
                {
                    "model": model_name,
                    "metric": metric,
                    "mean": float(group[metric].mean()),
                    "std": float(group[metric].std(ddof=1)),
                    "min": float(group[metric].min()),
                    "max": float(group[metric].max()),
                }
            )

    return pd.DataFrame(rows)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_v4finbench(DATA_PATH)
    folds = assign_grouped_folds(df)

    results: list[dict[str, float | int | str]] = []

    for fold in range(N_FOLDS):
        print(f"\n=== Fold {fold} ===")

        train_df, validation_df, test_df = get_fold_partitions(
            df,
            folds,
            fold=fold,
        )

        print(
            "Rows:",
            len(train_df),
            len(validation_df),
            len(test_df),
        )

        print(
            "Positive rates:",
            train_df[TARGET_COLUMN].mean(),
            validation_df[TARGET_COLUMN].mean(),
            test_df[TARGET_COLUMN].mean(),
        )

        logistic_metrics = evaluate_logistic(
            train_df,
            validation_df,
            test_df,
        )
        logistic_metrics.update(
            {
                "model": "logistic_regression",
                "fold": fold,
            }
        )
        results.append(logistic_metrics)

        print(
            "Logistic:",
            "ROC-AUC",
            logistic_metrics["roc_auc"],
            "PR-AUC",
            logistic_metrics["pr_auc"],
            "F1",
            logistic_metrics["f1"],
        )

        xgboost_metrics = evaluate_xgboost(
            train_df,
            validation_df,
            test_df,
        )
        xgboost_metrics.update(
            {
                "model": "xgboost",
                "fold": fold,
            }
        )
        results.append(xgboost_metrics)

        print(
            "XGBoost:",
            "ROC-AUC",
            xgboost_metrics["roc_auc"],
            "PR-AUC",
            xgboost_metrics["pr_auc"],
            "F1",
            xgboost_metrics["f1"],
        )

    results_df = pd.DataFrame(results)
    summary_df = summarise_results(results_df)

    results_df.to_csv(
        OUTPUT_DIR / "fold_metrics.csv",
        index=False,
    )

    summary_df.to_csv(
        OUTPUT_DIR / "summary_metrics.csv",
        index=False,
    )

    with (
        OUTPUT_DIR / "results.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            results,
            handle,
            indent=2,
        )

    print("\n=== Summary ===")
    print(
        summary_df.to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()
from __future__ import annotations

import json
from pathlib import Path

from investment_sim.ml.calibration import ProbabilityCalibrator
from investment_sim.ml.dataset import TARGET_COLUMN, load_v4finbench
from investment_sim.ml.evaluate import (
    choose_f1_threshold,
    evaluate_probabilities,
)
from investment_sim.ml.splits import assign_grouped_folds, get_fold_partitions
from investment_sim.ml.train import (
    predict_xgboost_probabilities,
    train_xgboost,
)

DATA_PATH = Path("data/ml/raw/company_years_h2.parquet")
OUTPUT_DIR = Path("evaluation/ml/calibration")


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

    validation_raw = predict_xgboost_probabilities(
        trained_model,
        validation_df,
    )

    test_raw = predict_xgboost_probabilities(
        trained_model,
        test_df,
    )

    calibrator = ProbabilityCalibrator()

    calibrator.fit(
        validation_raw,
        validation_df[TARGET_COLUMN],
    )

    validation_calibrated = calibrator.transform(
        validation_raw,
    )

    test_calibrated = calibrator.transform(
        test_raw,
    )

    calibrated_threshold = choose_f1_threshold(
        validation_df[TARGET_COLUMN],
        validation_calibrated,
    )

    raw_validation_metrics = evaluate_probabilities(
        validation_df[TARGET_COLUMN],
        validation_raw,
        threshold=0.5,
    )

    calibrated_validation_metrics = evaluate_probabilities(
        validation_df[TARGET_COLUMN],
        validation_calibrated,
        threshold=calibrated_threshold,
    )

    raw_test_metrics = evaluate_probabilities(
        test_df[TARGET_COLUMN],
        test_raw,
        threshold=0.5,
    )

    calibrated_test_metrics = evaluate_probabilities(
        test_df[TARGET_COLUMN],
        test_calibrated,
        threshold=calibrated_threshold,
    )

    results = {
        "validation": {
            "raw": raw_validation_metrics.to_dict(),
            "calibrated": calibrated_validation_metrics.to_dict(),
        },
        "test": {
            "raw": raw_test_metrics.to_dict(),
            "calibrated": calibrated_test_metrics.to_dict(),
        },
        "mean_raw_test_probability": float(test_raw.mean()),
        "mean_calibrated_test_probability": float(
            test_calibrated.mean()
        ),
        "observed_test_prevalence": float(
            test_df[TARGET_COLUMN].mean()
        ),
        "calibrated_threshold": float(calibrated_threshold),
    }

    with (
        OUTPUT_DIR / "calibration_results.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            results,
            handle,
            indent=2,
        )

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
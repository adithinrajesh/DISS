from __future__ import annotations

import json
from pathlib import Path

import joblib

from investment_sim.ml.calibration import ProbabilityCalibrator
from investment_sim.ml.dataset import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    load_v4finbench,
)
from investment_sim.ml.evaluate import choose_f1_threshold
from investment_sim.ml.splits import assign_grouped_folds
from investment_sim.ml.train import (
    predict_xgboost_probabilities,
    train_xgboost,
)

DATA_PATH = Path("data/ml/raw/company_years_h2.parquet")
OUTPUT_DIR = Path("data/ml/processed")
ARTIFACT_PATH = OUTPUT_DIR / "northstar_financial_risk.joblib"
METADATA_PATH = OUTPUT_DIR / "northstar_financial_risk_metadata.json"


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_v4finbench(DATA_PATH)
    folds = assign_grouped_folds(df)

    train_df = df.loc[folds.isin([0, 1, 2])].copy()
    early_stopping_df = df.loc[folds == 3].copy()
    calibration_df = df.loc[folds == 4].copy()

    print("Training rows:", len(train_df))
    print("Early-stopping rows:", len(early_stopping_df))
    print("Calibration rows:", len(calibration_df))

    trained_model = train_xgboost(
        train_df,
        early_stopping_df,
    )

    calibration_raw = predict_xgboost_probabilities(
        trained_model,
        calibration_df,
    )

    calibrator = ProbabilityCalibrator()

    calibrator.fit(
        calibration_raw,
        calibration_df[TARGET_COLUMN],
    )

    calibration_probabilities = calibrator.transform(
        calibration_raw,
    )

    threshold = choose_f1_threshold(
        calibration_df[TARGET_COLUMN],
        calibration_probabilities,
    )

    benchmark_prevalence = float(
        calibration_df[TARGET_COLUMN].mean()
    )

    artifact = {
        "trained_model": trained_model,
        "calibrator": calibrator,
        "threshold": float(threshold),
        "benchmark_prevalence": benchmark_prevalence,
        "feature_columns": FEATURE_COLUMNS,
        "prediction_horizon": "one_year",
        "dataset": "V4FinBench",
    }

    joblib.dump(
        artifact,
        ARTIFACT_PATH,
    )

    metadata = {
        "dataset": "V4FinBench",
        "prediction_horizon": "one_year",
        "feature_columns": FEATURE_COLUMNS,
        "training_folds": [0, 1, 2],
        "early_stopping_fold": 3,
        "calibration_fold": 4,
        "best_iteration": int(
            trained_model.model.best_iteration
        ),
        "calibrated_threshold": float(threshold),
        "benchmark_prevalence": benchmark_prevalence,
    }

    with METADATA_PATH.open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            metadata,
            handle,
            indent=2,
        )

    print("\nArtifact saved:")
    print(ARTIFACT_PATH)

    print("\nMetadata:")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
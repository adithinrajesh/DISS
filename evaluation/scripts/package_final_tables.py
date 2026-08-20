from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from investment_sim.financials.xbrl_facts import FinancialFactSet
from investment_sim.ml.service import FinancialRiskService
from investment_sim.ml.xbrl_adapter import (
    build_northstar_inputs_from_fact_set,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TABLES_DIR = (
    PROJECT_ROOT
    / "evaluation"
    / "tables"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "evaluation"
    / "results"
    / "final"
)

ABLATION_RUNS = (
    TABLES_DIR
    / "ablation_runs.csv"
)

ML_CV_SOURCE = (
    PROJECT_ROOT
    / "evaluation"
    / "ml"
    / "cross_validation"
    / "summary_metrics.csv"
)

ML_CALIBRATION_SOURCE = (
    PROJECT_ROOT
    / "evaluation"
    / "ml"
    / "calibration"
    / "calibration_results.json"
)

ML_SHAP_SOURCE = (
    PROJECT_ROOT
    / "evaluation"
    / "ml"
    / "explainability"
    / "global_feature_importance.csv"
)

FACT_SET_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "financial_facts"
    / "northstar_fy2025.json"
)

ML_ARTIFACT_PATH = (
    PROJECT_ROOT
    / "data"
    / "ml"
    / "processed"
    / "northstar_financial_risk.joblib"
)

CONDITION_ORDER = ["A", "B", "C", "D"]


def safe_div(
    numerator: float | int,
    denominator: float | int,
) -> float | None:
    if denominator == 0:
        return None
    return float(numerator) / float(denominator)


def as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {
        "1",
        "true",
        "yes",
    }


def numeric(
    frame: pd.DataFrame,
    column: str,
) -> pd.Series:
    return pd.to_numeric(
        frame[column],
        errors="coerce",
    )


def primary_runs(
    runs: pd.DataFrame,
) -> pd.DataFrame:
    frame = runs.copy()

    frame["_timestamp"] = pd.to_datetime(
        frame["timestamp_utc"],
        utc=True,
        errors="coerce",
    )

    if frame["_timestamp"].isna().any():
        raise ValueError(
            "Could not parse one or more ablation timestamps."
        )

    frame = (
        frame.sort_values(
            [
                "condition",
                "analyst_profile",
                "_timestamp",
                "run_id",
            ]
        )
        .drop_duplicates(
            subset=[
                "condition",
                "analyst_profile",
            ],
            keep="first",
        )
        .drop(columns=["_timestamp"])
    )

    counts = (
        frame.groupby("condition")
        ["run_id"]
        .count()
        .to_dict()
    )

    expected = {
        condition: 7
        for condition in CONDITION_ORDER
    }

    if counts != expected:
        raise ValueError(
            "Expected seven primary profiles per condition, "
            f"got {counts}."
        )

    return frame


def weighted_rate(
    group: pd.DataFrame,
    numerator_column: str,
    denominator_column: str,
) -> float | None:
    numerator = (
        numeric(
            group,
            numerator_column,
        )
        .fillna(0)
        .sum()
    )

    denominator = (
        numeric(
            group,
            denominator_column,
        )
        .fillna(0)
        .sum()
    )

    return safe_div(
        numerator,
        denominator,
    )


def main_ablation_summary(
    runs: pd.DataFrame,
) -> pd.DataFrame:
    primary = primary_runs(
        runs
    )

    rows: list[dict[str, Any]] = []

    for condition in CONDITION_ORDER:
        group = primary[
            primary["condition"]
            == condition
        ]

        completed = group[
            "simulation_complete"
        ].map(as_bool)

        forced_guard = group[
            "final_forced_by_max_turn_guard"
        ].map(as_bool)

        total_claims = (
            numeric(
                group,
                "total_claims",
            )
            .fillna(0)
            .sum()
        )

        claims_with_evidence = (
            numeric(
                group,
                "evidence_attribution_coverage",
            )
            * numeric(
                group,
                "total_claims",
            )
        ).fillna(0).sum()

        verified_incorrect = (
            numeric(
                group,
                "verified_incorrect_turns",
            )
            .fillna(0)
            .sum()
        )

        correction_triggers = (
            numeric(
                group,
                "numerical_correction_trigger_turns",
            )
            .fillna(0)
            .sum()
        )

        rows.append(
            {
                "condition": condition,
                "runs": len(group),
                "completion_rate": float(
                    completed.mean()
                ),
                "mean_turns": float(
                    numeric(
                        group,
                        "turns_completed",
                    ).mean()
                ),
                "forced_max_turn_guard_rate": float(
                    forced_guard.mean()
                ),
                "supported_claim_rate": (
                    weighted_rate(
                        group,
                        "supported_claims",
                        "total_claims",
                    )
                ),
                "partial_claim_rate": (
                    weighted_rate(
                        group,
                        "partially_supported_claims",
                        "total_claims",
                    )
                ),
                "unsupported_claim_rate": (
                    weighted_rate(
                        group,
                        "unsupported_claims",
                        "total_claims",
                    )
                ),
                "contradicted_claim_rate": (
                    weighted_rate(
                        group,
                        "contradicted_claims",
                        "total_claims",
                    )
                ),
                "not_verifiable_claim_rate": (
                    weighted_rate(
                        group,
                        "not_verifiable_claims",
                        "total_claims",
                    )
                ),
                "evidence_attribution_coverage": (
                    safe_div(
                        claims_with_evidence,
                        total_claims,
                    )
                ),
                "mean_focus_issue_coverage_rate": float(
                    numeric(
                        group,
                        "focus_issue_coverage_rate",
                    ).mean()
                ),
                "numerical_correction_trigger_rate": (
                    safe_div(
                        correction_triggers,
                        verified_incorrect,
                    )
                ),
                "mean_llm_latency_seconds_per_run": float(
                    numeric(
                        group,
                        "llm_latency_seconds",
                    ).mean()
                ),
                "mean_total_tokens_per_run": float(
                    numeric(
                        group,
                        "total_tokens",
                    ).mean()
                ),
                "retry_call_rate": (
                    safe_div(
                        numeric(
                            group,
                            "retry_calls",
                        )
                        .fillna(0)
                        .sum(),
                        numeric(
                            group,
                            "llm_calls",
                        )
                        .fillna(0)
                        .sum(),
                    )
                ),
            }
        )

    return pd.DataFrame(rows)


def ml_cross_validation_table() -> pd.DataFrame:
    frame = pd.read_csv(
        ML_CV_SOURCE
    )

    rows: list[dict[str, Any]] = []

    for model, group in frame.groupby(
        "model",
        sort=False,
    ):
        row: dict[str, Any] = {
            "model": model,
        }

        for _, item in group.iterrows():
            metric = str(
                item["metric"]
            )

            row[
                f"{metric}_mean"
            ] = float(
                item["mean"]
            )

            row[
                f"{metric}_std"
            ] = float(
                item["std"]
            )

        rows.append(row)

    return pd.DataFrame(rows)


def ml_calibration_table() -> pd.DataFrame:
    payload = json.loads(
        ML_CALIBRATION_SOURCE.read_text(
            encoding="utf-8"
        )
    )

    test = payload["test"]

    return pd.DataFrame(
        [
            {
                "split": "test",
                "raw_roc_auc": (
                    test["raw"]["roc_auc"]
                ),
                "calibrated_roc_auc": (
                    test["calibrated"][
                        "roc_auc"
                    ]
                ),
                "raw_pr_auc": (
                    test["raw"]["pr_auc"]
                ),
                "calibrated_pr_auc": (
                    test["calibrated"][
                        "pr_auc"
                    ]
                ),
                "raw_brier_score": (
                    test["raw"][
                        "brier_score"
                    ]
                ),
                "calibrated_brier_score": (
                    test["calibrated"][
                        "brier_score"
                    ]
                ),
                "mean_raw_probability": (
                    payload[
                        "mean_raw_test_probability"
                    ]
                ),
                "mean_calibrated_probability": (
                    payload[
                        "mean_calibrated_test_probability"
                    ]
                ),
                "observed_prevalence": (
                    payload[
                        "observed_test_prevalence"
                    ]
                ),
                "calibrated_threshold": (
                    payload[
                        "calibrated_threshold"
                    ]
                ),
            }
        ]
    )


def northstar_worked_example() -> pd.DataFrame:
    fact_set = (
        FinancialFactSet
        .model_validate_json(
            FACT_SET_PATH.read_text(
                encoding="utf-8"
            )
        )
    )

    inputs = (
        build_northstar_inputs_from_fact_set(
            fact_set
        )
    )

    service = FinancialRiskService(
        artifact_path=ML_ARTIFACT_PATH
    )

    signal = service.predict(
        inputs
    )

    top_drivers = [
        {
            "rank": rank,
            "feature": driver.feature,
            "feature_value": (
                driver.feature_value
            ),
            "shap_value": (
                driver.shap_value
            ),
            "direction": (
                driver.direction
            ),
        }
        for rank, driver in enumerate(
            signal.top_drivers,
            start=1,
        )
    ]

    return pd.DataFrame(
        [
            {
                "calibrated_distress_probability": (
                    signal.calibrated_probability
                ),
                "benchmark_prevalence": (
                    signal.benchmark_prevalence
                ),
                "relative_risk": (
                    signal.relative_risk
                ),
                "risk_bucket": (
                    signal.risk_bucket.value
                ),
                "decision_threshold": (
                    signal.threshold
                ),
                "top_drivers_json": (
                    json.dumps(
                        top_drivers
                    )
                ),
            }
        ]
    )


def write_markdown(
    *,
    path: Path,
    title: str,
    frame: pd.DataFrame,
    note: str,
) -> None:
    headers = list(
        frame.columns
    )

    lines = [
        f"# {title}",
        "",
        "| "
        + " | ".join(headers)
        + " |",
        "|"
        + "|".join(
            "---"
            if index == 0
            else "---:"
            for index in range(
                len(headers)
            )
        )
        + "|",
    ]

    for _, row in frame.iterrows():
        values: list[str] = []

        for value in row.tolist():
            if value is None:
                values.append("n/a")
            elif isinstance(
                value,
                float,
            ):
                values.append(
                    f"{value:.6f}"
                )
            else:
                text = str(value).replace(
                    "|",
                    "/",
                )
                values.append(text)

        lines.append(
            "| "
            + " | ".join(values)
            + " |"
        )

    lines.extend(
        [
            "",
            f"Note: {note}",
        ]
    )

    path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Package final dissertation tables from "
            "existing Northstar evaluation outputs."
        )
    )
    parser.parse_args()

    TABLES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    runs = pd.read_csv(
        ABLATION_RUNS
    )

    if len(runs) != 92:
        raise ValueError(
            "Expected 92 aggregated runs before final "
            f"packaging, found {len(runs)}."
        )

    ablation = (
        main_ablation_summary(
            runs
        )
    )

    ml_cv = (
        ml_cross_validation_table()
    )

    ml_calibration = (
        ml_calibration_table()
    )

    ml_shap = pd.read_csv(
        ML_SHAP_SOURCE
    )

    worked_example = (
        northstar_worked_example()
    )

    outputs = {
        "ablation_main_summary.csv": (
            ablation
        ),
        "ml_cross_validation_comparison.csv": (
            ml_cv
        ),
        "ml_calibration_summary.csv": (
            ml_calibration
        ),
        "ml_shap_importance.csv": (
            ml_shap
        ),
        "northstar_ml_worked_example.csv": (
            worked_example
        ),
    }

    for filename, frame in outputs.items():
        frame.to_csv(
            TABLES_DIR / filename,
            index=False,
        )

    write_markdown(
        path=TABLES_DIR
        / "ablation_main_summary.md",
        title=(
            "Northstar balanced A/B/C/D ablation"
        ),
        frame=ablation,
        note=(
            "Uses the earliest run for each of seven analyst "
            "profiles in each condition, preserving the balanced "
            "28-run first-pass design. Robustness repeats are "
            "reported separately."
        ),
    )

    write_markdown(
        path=TABLES_DIR
        / "ml_cross_validation_comparison.md",
        title=(
            "Northstar auxiliary ML cross-validation comparison"
        ),
        frame=ml_cv,
        note=(
            "The supervised model predicts one-year financial "
            "distress in V4FinBench. It does not predict "
            "investment returns or determine the recommendation."
        ),
    )

    write_markdown(
        path=TABLES_DIR
        / "ml_calibration_summary.md",
        title=(
            "Northstar auxiliary ML calibration"
        ),
        frame=ml_calibration,
        note=(
            "Calibration changes probability behaviour and Brier "
            "score while preserving ranking metrics such as "
            "ROC-AUC and PR-AUC."
        ),
    )

    write_markdown(
        path=TABLES_DIR
        / "northstar_ml_worked_example.md",
        title=(
            "Northstar auxiliary financial-risk worked example"
        ),
        frame=worked_example,
        note=(
            "This is an auxiliary financial-distress signal. "
            "SHAP driver direction is predictive, not causal."
        ),
    )

    manifest = {
        "timestamp_utc": (
            datetime.now(
                UTC
            ).isoformat()
        ),
        "balanced_primary_ablation_runs": 28,
        "stored_ablation_and_robustness_runs": 92,
        "tables": sorted(
            str(
                path.relative_to(
                    PROJECT_ROOT
                )
            )
            for path in TABLES_DIR.glob(
                "*.csv"
            )
        ),
    }

    (
        RESULTS_DIR
        / "final_table_manifest.json"
    ).write_text(
        json.dumps(
            manifest,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        "Final dissertation tables packaged"
    )
    print(
        "Balanced main ablation runs: 28"
    )
    print(
        "Stored ablation + robustness runs: 92"
    )
    print(
        "ML outputs packaged without retraining"
    )
    print(
        "Saved: evaluation/tables/"
        "ablation_main_summary.csv"
    )
    print(
        "Saved: evaluation/tables/"
        "ml_cross_validation_comparison.csv"
    )
    print(
        "Saved: evaluation/tables/"
        "ml_calibration_summary.csv"
    )
    print(
        "Saved: evaluation/tables/"
        "northstar_ml_worked_example.csv"
    )


if __name__ == "__main__":
    main()
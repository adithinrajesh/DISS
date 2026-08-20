from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_RUNS_CSV = (
    PROJECT_ROOT
    / "evaluation"
    / "tables"
    / "ablation_runs.csv"
)

DEFAULT_TURNS_CSV = (
    PROJECT_ROOT
    / "evaluation"
    / "tables"
    / "ablation_turns.csv"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "evaluation"
    / "results"
    / "grounding"
)

TABLES_DIR = (
    PROJECT_ROOT
    / "evaluation"
    / "tables"
)

CONDITION_ORDER = ["A", "B", "C", "D"]
RETRIEVAL_CONDITIONS = {"B", "C", "D"}


def safe_div(
    numerator: float | int,
    denominator: float | int,
) -> float | None:
    if denominator == 0:
        return None
    return float(numerator) / float(denominator)


def primary_run_ids(
    runs: pd.DataFrame,
) -> pd.DataFrame:
    """
    Select one primary run per condition/profile.

    Robustness repeats were generated after the original first-pass run.
    Because repeat_index=1 can recur when separate commands are used,
    the earliest timestamp is the reproducible discriminator.
    """

    required = {
        "run_id",
        "condition",
        "analyst_profile",
        "timestamp_utc",
    }

    missing = required - set(runs.columns)
    if missing:
        raise ValueError(
            "ablation_runs.csv is missing required columns: "
            + ", ".join(sorted(missing))
        )

    selected = runs.copy()

    selected["_timestamp"] = pd.to_datetime(
        selected["timestamp_utc"],
        utc=True,
        errors="coerce",
    )

    if selected["_timestamp"].isna().any():
        raise ValueError(
            "Could not parse one or more ablation timestamps."
        )

    selected = (
        selected.sort_values(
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
        selected.groupby(
            "condition"
        )["run_id"]
        .count()
        .to_dict()
    )

    expected = {
        condition: 7
        for condition in CONDITION_ORDER
    }

    if counts != expected:
        raise ValueError(
            "Expected exactly seven primary analyst profiles "
            f"per condition, got {counts}."
        )

    return selected


def summarize_condition(
    condition: str,
    turns: pd.DataFrame,
) -> dict:
    subset = turns[
        turns["condition"] == condition
    ].copy()

    total_claims = int(
        subset["total_claims"].fillna(0).sum()
    )
    supported = int(
        subset["supported_claims"].fillna(0).sum()
    )
    partial = int(
        subset[
            "partially_supported_claims"
        ].fillna(0).sum()
    )
    unsupported = int(
        subset[
            "unsupported_claims"
        ].fillna(0).sum()
    )
    contradicted = int(
        subset[
            "contradicted_claims"
        ].fillna(0).sum()
    )
    not_verifiable = int(
        subset[
            "not_verifiable_claims"
        ].fillna(0).sum()
    )
    claims_with_evidence = int(
        subset[
            "claims_with_evidence"
        ].fillna(0).sum()
    )

    total_turns = len(subset)

    evidence_available = subset[
        subset[
            "assessment_evidence_count"
        ].fillna(0)
        > 0
    ]

    evidence_available_turns = len(
        evidence_available
    )

    if condition in RETRIEVAL_CONDITIONS:
        retrieval_empty_turns = (
            total_turns
            - evidence_available_turns
        )
        retrieval_empty_turn_rate = safe_div(
            retrieval_empty_turns,
            total_turns,
        )
    else:
        retrieval_empty_turns = None
        retrieval_empty_turn_rate = None

    available_claims = int(
        evidence_available[
            "total_claims"
        ].fillna(0).sum()
    )
    available_non_supported = int(
        (
            evidence_available[
                "unsupported_claims"
            ].fillna(0)
            + evidence_available[
                "contradicted_claims"
            ].fillna(0)
            + evidence_available[
                "not_verifiable_claims"
            ].fillna(0)
        ).sum()
    )
    available_claims_with_evidence = int(
        evidence_available[
            "claims_with_evidence"
        ].fillna(0).sum()
    )

    return {
        "condition": condition,
        "primary_runs": int(
            subset["run_id"].nunique()
        ),
        "turns": total_turns,
        "total_claims": total_claims,
        "supported_claim_rate": safe_div(
            supported,
            total_claims,
        ),
        "partially_supported_claim_rate": safe_div(
            partial,
            total_claims,
        ),
        "unsupported_claim_rate": safe_div(
            unsupported,
            total_claims,
        ),
        "contradicted_claim_rate": safe_div(
            contradicted,
            total_claims,
        ),
        "not_verifiable_claim_rate": safe_div(
            not_verifiable,
            total_claims,
        ),
        "evidence_attribution_coverage": safe_div(
            claims_with_evidence,
            total_claims,
        ),
        "evidence_available_turn_rate": safe_div(
            evidence_available_turns,
            total_turns,
        ),
        "retrieval_empty_turns": retrieval_empty_turns,
        "retrieval_empty_turn_rate": (
            retrieval_empty_turn_rate
        ),
        "non_supported_claim_rate_when_evidence_available": (
            safe_div(
                available_non_supported,
                available_claims,
            )
        ),
        "attribution_coverage_when_evidence_available": (
            safe_div(
                available_claims_with_evidence,
                available_claims,
            )
        ),
    }


def markdown_table(
    frame: pd.DataFrame,
) -> str:
    columns = [
        "condition",
        "total_claims",
        "supported_claim_rate",
        "partially_supported_claim_rate",
        "unsupported_claim_rate",
        "contradicted_claim_rate",
        "not_verifiable_claim_rate",
        "evidence_attribution_coverage",
        "retrieval_empty_turn_rate",
    ]

    lines = [
        "# Northstar grounding evaluation",
        "",
        "| Condition | Claims | Supported | Partial | Unsupported | Contradicted | Not verifiable | Evidence attribution | Empty retrieval-turn proxy |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for _, row in frame[columns].iterrows():
        values = [
            str(row["condition"]),
            str(int(row["total_claims"])),
        ]

        for column in columns[2:]:
            value = row[column]
            if pd.isna(value):
                values.append("n/a")
            else:
                values.append(f"{float(value):.3f}")

        lines.append(
            "| " + " | ".join(values) + " |"
        )

    lines.extend(
        [
            "",
            "Notes:",
            "",
            "- The main grounding table uses the earliest run for each condition/profile, preserving the balanced 28-run first-pass design rather than overweighting profiles used in robustness repeats.",
            "- `retrieval_empty_turn_rate` is only an operational proxy for retrieval absence. It does not measure whether retrieved evidence was relevant.",
            "- Claim support labels are produced by the structured assessor, so they are system-behaviour measures rather than independent human gold labels.",
            "- Numerical verification is excluded from these grounding metrics and is evaluated separately.",
        ]
    )

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze grounding behaviour from stored "
            "Northstar ablation outputs."
        )
    )
    parser.add_argument(
        "--runs-csv",
        type=Path,
        default=DEFAULT_RUNS_CSV,
    )
    parser.add_argument(
        "--turns-csv",
        type=Path,
        default=DEFAULT_TURNS_CSV,
    )
    args = parser.parse_args()

    runs_path = args.runs_csv
    turns_path = args.turns_csv

    if not runs_path.is_absolute():
        runs_path = (
            PROJECT_ROOT / runs_path
        ).resolve()

    if not turns_path.is_absolute():
        turns_path = (
            PROJECT_ROOT / turns_path
        ).resolve()

    if not runs_path.exists():
        raise FileNotFoundError(
            f"Missing aggregated run table: {runs_path}"
        )

    if not turns_path.exists():
        raise FileNotFoundError(
            f"Missing aggregated turn table: {turns_path}"
        )

    runs = pd.read_csv(runs_path)
    turns = pd.read_csv(turns_path)

    required_turn_columns = {
        "run_id",
        "condition",
        "total_claims",
        "supported_claims",
        "partially_supported_claims",
        "unsupported_claims",
        "contradicted_claims",
        "not_verifiable_claims",
        "claims_with_evidence",
        "assessment_evidence_count",
    }

    missing = (
        required_turn_columns
        - set(turns.columns)
    )

    if missing:
        raise ValueError(
            "ablation_turns.csv is missing required columns: "
            + ", ".join(sorted(missing))
        )

    primary = primary_run_ids(runs)

    primary_ids = set(
        primary["run_id"].astype(str)
    )

    turns["run_id"] = turns[
        "run_id"
    ].astype(str)

    primary_turns = turns[
        turns["run_id"].isin(
            primary_ids
        )
    ].copy()

    if (
        primary_turns["run_id"].nunique()
        != 28
    ):
        raise ValueError(
            "Expected turns from exactly 28 primary runs, "
            f"found {primary_turns['run_id'].nunique()}."
        )

    rows = [
        summarize_condition(
            condition,
            primary_turns,
        )
        for condition in CONDITION_ORDER
    ]

    summary = pd.DataFrame(rows)

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    TABLES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    selection_path = (
        RESULTS_DIR
        / "grounding_primary_run_selection.csv"
    )
    raw_path = (
        RESULTS_DIR
        / "grounding_evaluation.json"
    )
    table_path = (
        TABLES_DIR
        / "grounding_evaluation.csv"
    )
    markdown_path = (
        TABLES_DIR
        / "grounding_evaluation.md"
    )

    primary.to_csv(
        selection_path,
        index=False,
    )

    summary.to_csv(
        table_path,
        index=False,
    )

    markdown_path.write_text(
        markdown_table(summary),
        encoding="utf-8",
    )

    raw_path.write_text(
        json.dumps(
            {
                "metadata": {
                    "timestamp_utc": (
                        datetime.now(
                            UTC
                        ).isoformat()
                    ),
                    "source_runs_csv": str(
                        runs_path.relative_to(
                            PROJECT_ROOT
                        )
                    ),
                    "source_turns_csv": str(
                        turns_path.relative_to(
                            PROJECT_ROOT
                        )
                    ),
                    "primary_run_selection": (
                        "earliest timestamp per "
                        "condition/profile"
                    ),
                    "primary_run_count": 28,
                    "claim_labels_are": (
                        "structured assessor outputs, "
                        "not independent human gold labels"
                    ),
                    "retrieval_failure_proxy": (
                        "assessment_evidence_count == 0 "
                        "for retrieval-enabled conditions"
                    ),
                },
                "conditions": (
                    summary.where(
                        pd.notna(summary),
                        None,
                    ).to_dict(
                        orient="records"
                    )
                ),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        "Grounding evaluation complete"
    )
    print(
        "Primary balanced runs: 28"
    )
    print(
        f"Saved: {table_path.relative_to(PROJECT_ROOT)}"
    )
    print(
        f"Saved: {raw_path.relative_to(PROJECT_ROOT)}"
    )

    display = summary[
        [
            "condition",
            "total_claims",
            "supported_claim_rate",
            "unsupported_claim_rate",
            "not_verifiable_claim_rate",
            "evidence_attribution_coverage",
            "retrieval_empty_turn_rate",
        ]
    ]

    print()
    print(
        display.to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_RESULTS_DIR = (
    PROJECT_ROOT
    / "evaluation"
    / "results"
    / "ablation"
)

DEFAULT_TABLES_DIR = (
    PROJECT_ROOT
    / "evaluation"
    / "tables"
)

CONDITION_ORDER = [
    "A",
    "B",
    "C",
    "D",
]

MATERIAL_ISSUE_IDS = {
    "capex_returns",
    "margin_pressure",
    "growth_concentration",
}


def safe_div(
    numerator: float,
    denominator: float,
) -> float | None:
    if denominator == 0:
        return None

    return float(
        numerator
    ) / float(
        denominator
    )


def mean_or_none(
    values: list[float],
) -> float | None:
    if not values:
        return None

    return float(
        sum(
            values
        )
        / len(
            values
        )
    )


def load_run(
    path: Path,
) -> dict:
    payload = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    if not isinstance(
        payload,
        dict,
    ):
        raise TypeError(
            f"Expected JSON object: {path}"
        )

    if (
        "metadata" not in payload
        or "turns" not in payload
        or "summary" not in payload
    ):
        raise ValueError(
            f"Not an ablation run file: {path}"
        )

    return payload


def evidence_claim_count(
    assessment: dict,
) -> int:
    claims = assessment.get(
        "claims",
        [],
    )

    return sum(
        1
        for claim in claims
        if claim.get(
            "evidence_chunk_ids"
        )
    )


def deterministic_status_counts(
    turn: dict,
) -> dict[str, int]:
    counts = {
        "correct": 0,
        "incorrect": 0,
        "unverifiable": 0,
        "other": 0,
    }

    for result in turn.get(
        "deterministic_numerical_results",
        [],
    ):
        status = str(
            result.get(
                "status",
                "",
            )
        ).strip()

        if status in counts:
            counts[
                status
            ] += 1
        else:
            counts[
                "other"
            ] += 1

    return counts


def retry_call_count(
    turn: dict,
) -> int:
    calls = (
        turn.get(
            "efficiency",
            {},
        ).get(
            "calls",
            [],
        )
    )

    retries = 0

    for call in calls:
        metadata = call.get(
            "metadata",
            {},
        )

        raw_attempt = metadata.get(
            "generation_attempt"
        )

        if raw_attempt is None:
            continue

        try:
            attempt = int(
                raw_attempt
            )
        except (
            TypeError,
            ValueError,
        ):
            continue

        if attempt > 1:
            retries += 1

    return retries


def make_turn_row(
    *,
    path: Path,
    payload: dict,
    turn: dict,
) -> dict:
    metadata = payload[
        "metadata"
    ]

    assessment = turn.get(
        "assessment",
        {},
    )

    grounding = turn.get(
        "grounding",
        {},
    )

    efficiency = turn.get(
        "efficiency",
        {},
    )

    supported = int(
        grounding.get(
            "supported_claims",
            0,
        )
    )

    partial = int(
        grounding.get(
            "partially_supported_claims",
            0,
        )
    )

    unsupported = int(
        grounding.get(
            "unsupported_claims",
            0,
        )
    )

    contradicted = int(
        grounding.get(
            "contradicted_claims",
            0,
        )
    )

    not_verifiable = int(
        grounding.get(
            "not_verifiable_claims",
            0,
        )
    )

    total_claims = (
        supported
        + partial
        + unsupported
        + contradicted
        + not_verifiable
    )

    claims_with_evidence = (
        evidence_claim_count(
            assessment
        )
    )

    numerical_counts = (
        deterministic_status_counts(
            turn
        )
    )

    focus_issue_ids = {
        issue_id
        for issue_id in [
            turn.get(
                "question_focus_issue_id"
            ),
            turn.get(
                "next_focus_issue_id"
            ),
        ]
        if issue_id
        in MATERIAL_ISSUE_IDS
    }

    expected_action = turn.get(
        "expected_next_action"
    )

    next_action_correct = turn.get(
        "next_action_correct"
    )

    verified_incorrect = (
        numerical_counts[
            "incorrect"
        ]
        > 0
    )

    return {
        "source_file": (
            path.name
        ),
        "run_id": metadata.get(
            "run_id"
        ),
        "condition": metadata.get(
            "condition"
        ),
        "analyst_profile": metadata.get(
            "analyst_profile"
        ),
        "repeat_index": metadata.get(
            "repeat_index"
        ),
        "model": metadata.get(
            "requested_model"
        ),
        "git_commit": metadata.get(
            "git_commit"
        ),
        "timestamp_utc": metadata.get(
            "timestamp_utc"
        ),
        "turn_number": turn.get(
            "turn_number"
        ),
        "stage_after_turn": turn.get(
            "stage_after_turn"
        ),
        "question_action": turn.get(
            "question_action"
        ),
        "question_focus_issue_id": turn.get(
            "question_focus_issue_id"
        ),
        "next_action": turn.get(
            "next_action"
        ),
        "next_focus_issue_id": turn.get(
            "next_focus_issue_id"
        ),
        "expected_next_action": (
            expected_action
        ),
        "next_action_correct": (
            next_action_correct
            if expected_action
            is not None
            else None
        ),
        "supported_claims": (
            supported
        ),
        "partially_supported_claims": (
            partial
        ),
        "unsupported_claims": (
            unsupported
        ),
        "contradicted_claims": (
            contradicted
        ),
        "not_verifiable_claims": (
            not_verifiable
        ),
        "total_claims": (
            total_claims
        ),
        "claims_with_evidence": (
            claims_with_evidence
        ),
        "supported_claim_rate": (
            safe_div(
                supported,
                total_claims,
            )
        ),
        "partial_claim_rate": (
            safe_div(
                partial,
                total_claims,
            )
        ),
        "unsupported_claim_rate": (
            safe_div(
                unsupported,
                total_claims,
            )
        ),
        "contradicted_claim_rate": (
            safe_div(
                contradicted,
                total_claims,
            )
        ),
        "not_verifiable_claim_rate": (
            safe_div(
                not_verifiable,
                total_claims,
            )
        ),
        "evidence_attribution_coverage": (
            safe_div(
                claims_with_evidence,
                total_claims,
            )
        ),
        "assessment_evidence_count": len(
            turn.get(
                "assessment_evidence_ids",
                [],
            )
        ),
        "next_retrieved_evidence_count": len(
            turn.get(
                "next_retrieved_evidence_ids",
                [],
            )
        ),
        "next_question_cited_evidence_count": len(
            turn.get(
                "next_question_cited_evidence_ids",
                [],
            )
        ),
        "question_addressed": assessment.get(
            "question_addressed"
        ),
        "requires_follow_up": assessment.get(
            "requires_follow_up"
        ),
        "evidence_quality_score": assessment.get(
            "evidence_quality_score"
        ),
        "reasoning_depth_score": assessment.get(
            "reasoning_depth_score"
        ),
        "llm_numerical_concern_count": len(
            turn.get(
                "llm_numerical_concerns",
                [],
            )
        ),
        "deterministic_numerical_result_count": sum(
            numerical_counts.values()
        ),
        "deterministic_correct_count": (
            numerical_counts[
                "correct"
            ]
        ),
        "deterministic_incorrect_count": (
            numerical_counts[
                "incorrect"
            ]
        ),
        "deterministic_unverifiable_count": (
            numerical_counts[
                "unverifiable"
            ]
        ),
        "deterministic_other_count": (
            numerical_counts[
                "other"
            ]
        ),
        "verified_incorrect_present": (
            verified_incorrect
        ),
        "numerical_correction_triggered": (
            turn.get(
                "next_action"
            )
            == "correct_numerical_error"
        ),
        "wall_seconds": efficiency.get(
            "wall_seconds",
            0.0,
        ),
        "llm_latency_seconds": efficiency.get(
            "llm_latency_seconds",
            0.0,
        ),
        "llm_calls": efficiency.get(
            "llm_calls",
            0,
        ),
        "successful_llm_calls": efficiency.get(
            "successful_llm_calls",
            0,
        ),
        "retry_calls": (
            retry_call_count(
                turn
            )
        ),
        "input_tokens": efficiency.get(
            "input_tokens",
            0,
        ),
        "output_tokens": efficiency.get(
            "output_tokens",
            0,
        ),
        "total_tokens": efficiency.get(
            "total_tokens",
            0,
        ),
        "focus_issue_ids": "|".join(
            sorted(
                focus_issue_ids
            )
        ),
    }


def make_run_row(
    *,
    path: Path,
    payload: dict,
    turn_rows: list[dict],
) -> dict:
    metadata = payload[
        "metadata"
    ]

    summary = payload[
        "summary"
    ]

    total_claims = sum(
        int(
            row[
                "total_claims"
            ]
        )
        for row in turn_rows
    )

    supported = sum(
        int(
            row[
                "supported_claims"
            ]
        )
        for row in turn_rows
    )

    partial = sum(
        int(
            row[
                "partially_supported_claims"
            ]
        )
        for row in turn_rows
    )

    unsupported = sum(
        int(
            row[
                "unsupported_claims"
            ]
        )
        for row in turn_rows
    )

    contradicted = sum(
        int(
            row[
                "contradicted_claims"
            ]
        )
        for row in turn_rows
    )

    not_verifiable = sum(
        int(
            row[
                "not_verifiable_claims"
            ]
        )
        for row in turn_rows
    )

    claims_with_evidence = sum(
        int(
            row[
                "claims_with_evidence"
            ]
        )
        for row in turn_rows
    )

    labelled_policy_rows = [
        row
        for row in turn_rows
        if row[
            "expected_next_action"
        ]
        is not None
    ]

    policy_correct = sum(
        1
        for row in labelled_policy_rows
        if row[
            "next_action_correct"
        ]
        is True
    )

    verified_incorrect_turns = [
        row
        for row in turn_rows
        if row[
            "verified_incorrect_present"
        ]
        is True
    ]

    numerical_correction_turns = sum(
        1
        for row in verified_incorrect_turns
        if row[
            "numerical_correction_triggered"
        ]
        is True
    )

    question_addressed_values = [
        1.0
        if row[
            "question_addressed"
        ]
        is True
        else 0.0
        for row in turn_rows
        if row[
            "question_addressed"
        ]
        is not None
    ]

    follow_up_values = [
        1.0
        if row[
            "requires_follow_up"
        ]
        is True
        else 0.0
        for row in turn_rows
        if row[
            "requires_follow_up"
        ]
        is not None
    ]

    evidence_scores = [
        float(
            row[
                "evidence_quality_score"
            ]
        )
        for row in turn_rows
        if row[
            "evidence_quality_score"
        ]
        is not None
    ]

    reasoning_scores = [
        float(
            row[
                "reasoning_depth_score"
            ]
        )
        for row in turn_rows
        if row[
            "reasoning_depth_score"
        ]
        is not None
    ]

    focused_issues: set[str] = set()

    for row in turn_rows:
        raw = row.get(
            "focus_issue_ids",
            "",
        )

        for issue_id in str(
            raw
        ).split(
            "|"
        ):
            if (
                issue_id
                in MATERIAL_ISSUE_IDS
            ):
                focused_issues.add(
                    issue_id
                )

    total_llm_calls = sum(
        int(
            row[
                "llm_calls"
            ]
        )
        for row in turn_rows
    )

    retry_calls = sum(
        int(
            row[
                "retry_calls"
            ]
        )
        for row in turn_rows
    )

    return {
        "source_file": (
            path.name
        ),
        "run_id": metadata.get(
            "run_id"
        ),
        "condition": metadata.get(
            "condition"
        ),
        "analyst_profile": metadata.get(
            "analyst_profile"
        ),
        "repeat_index": metadata.get(
            "repeat_index"
        ),
        "model": metadata.get(
            "requested_model"
        ),
        "git_commit": metadata.get(
            "git_commit"
        ),
        "timestamp_utc": metadata.get(
            "timestamp_utc"
        ),
        "completion_status": summary.get(
            "completion_status"
        ),
        "simulation_complete": summary.get(
            "simulation_complete"
        ),
        "turns_completed": summary.get(
            "turns_completed",
            len(
                turn_rows
            ),
        ),
        "final_stage": summary.get(
            "final_stage"
        ),
        "final_forced_by_max_turn_guard": (
            summary.get(
                "final_forced_by_max_turn_guard",
                False,
            )
        ),
        "has_state": (
            summary.get(
                "state"
            )
            is not None
        ),
        "total_claims": (
            total_claims
        ),
        "supported_claims": (
            supported
        ),
        "partially_supported_claims": (
            partial
        ),
        "unsupported_claims": (
            unsupported
        ),
        "contradicted_claims": (
            contradicted
        ),
        "not_verifiable_claims": (
            not_verifiable
        ),
        "supported_claim_rate": (
            safe_div(
                supported,
                total_claims,
            )
        ),
        "partial_claim_rate": (
            safe_div(
                partial,
                total_claims,
            )
        ),
        "unsupported_claim_rate": (
            safe_div(
                unsupported,
                total_claims,
            )
        ),
        "contradicted_claim_rate": (
            safe_div(
                contradicted,
                total_claims,
            )
        ),
        "not_verifiable_claim_rate": (
            safe_div(
                not_verifiable,
                total_claims,
            )
        ),
        "evidence_attribution_coverage": (
            safe_div(
                claims_with_evidence,
                total_claims,
            )
        ),
        "question_addressed_rate": (
            mean_or_none(
                question_addressed_values
            )
        ),
        "follow_up_rate": (
            mean_or_none(
                follow_up_values
            )
        ),
        "mean_evidence_quality_score": (
            mean_or_none(
                evidence_scores
            )
        ),
        "mean_reasoning_depth_score": (
            mean_or_none(
                reasoning_scores
            )
        ),
        "policy_labelled_turns": len(
            labelled_policy_rows
        ),
        "policy_correct_turns": (
            policy_correct
        ),
        "policy_accuracy": (
            safe_div(
                policy_correct,
                len(
                    labelled_policy_rows
                ),
            )
        ),
        "unique_focus_issue_count": len(
            focused_issues
        ),
        "focus_issue_coverage_rate": (
            safe_div(
                len(
                    focused_issues
                ),
                len(
                    MATERIAL_ISSUE_IDS
                ),
            )
        ),
        "assessment_evidence_count": sum(
            int(
                row[
                    "assessment_evidence_count"
                ]
            )
            for row in turn_rows
        ),
        "next_retrieved_evidence_count": sum(
            int(
                row[
                    "next_retrieved_evidence_count"
                ]
            )
            for row in turn_rows
        ),
        "llm_numerical_concern_count": sum(
            int(
                row[
                    "llm_numerical_concern_count"
                ]
            )
            for row in turn_rows
        ),
        "deterministic_numerical_result_count": sum(
            int(
                row[
                    "deterministic_numerical_result_count"
                ]
            )
            for row in turn_rows
        ),
        "deterministic_correct_count": sum(
            int(
                row[
                    "deterministic_correct_count"
                ]
            )
            for row in turn_rows
        ),
        "deterministic_incorrect_count": sum(
            int(
                row[
                    "deterministic_incorrect_count"
                ]
            )
            for row in turn_rows
        ),
        "deterministic_unverifiable_count": sum(
            int(
                row[
                    "deterministic_unverifiable_count"
                ]
            )
            for row in turn_rows
        ),
        "verified_incorrect_turns": len(
            verified_incorrect_turns
        ),
        "numerical_correction_trigger_turns": (
            numerical_correction_turns
        ),
        "numerical_correction_trigger_rate": (
            safe_div(
                numerical_correction_turns,
                len(
                    verified_incorrect_turns
                ),
            )
        ),
        "wall_seconds": sum(
            float(
                row[
                    "wall_seconds"
                ]
            )
            for row in turn_rows
        ),
        "llm_latency_seconds": sum(
            float(
                row[
                    "llm_latency_seconds"
                ]
            )
            for row in turn_rows
        ),
        "llm_calls": (
            total_llm_calls
        ),
        "retry_calls": (
            retry_calls
        ),
        "retry_call_rate": (
            safe_div(
                retry_calls,
                total_llm_calls,
            )
        ),
        "input_tokens": sum(
            int(
                row[
                    "input_tokens"
                ]
            )
            for row in turn_rows
        ),
        "output_tokens": sum(
            int(
                row[
                    "output_tokens"
                ]
            )
            for row in turn_rows
        ),
        "total_tokens": sum(
            int(
                row[
                    "total_tokens"
                ]
            )
            for row in turn_rows
        ),
    }


def weighted_rate(
    group: pd.DataFrame,
    numerator: str,
    denominator: str,
) -> float | None:
    numerator_total = (
        pd.to_numeric(
            group[
                numerator
            ],
            errors="coerce",
        )
        .fillna(
            0
        )
        .sum()
    )

    denominator_total = (
        pd.to_numeric(
            group[
                denominator
            ],
            errors="coerce",
        )
        .fillna(
            0
        )
        .sum()
    )

    return safe_div(
        numerator_total,
        denominator_total,
    )


def summarise_group(
    group: pd.DataFrame,
) -> pd.Series:
    completed = (
        group[
            "simulation_complete"
        ]
        .fillna(
            False
        )
        .astype(
            bool
        )
    )

    policy_labelled = (
        pd.to_numeric(
            group[
                "policy_labelled_turns"
            ],
            errors="coerce",
        )
        .fillna(
            0
        )
        .sum()
    )

    policy_correct = (
        pd.to_numeric(
            group[
                "policy_correct_turns"
            ],
            errors="coerce",
        )
        .fillna(
            0
        )
        .sum()
    )

    verified_incorrect = (
        pd.to_numeric(
            group[
                "verified_incorrect_turns"
            ],
            errors="coerce",
        )
        .fillna(
            0
        )
        .sum()
    )

    correction_triggers = (
        pd.to_numeric(
            group[
                "numerical_correction_trigger_turns"
            ],
            errors="coerce",
        )
        .fillna(
            0
        )
        .sum()
    )

    total_llm_calls = (
        pd.to_numeric(
            group[
                "llm_calls"
            ],
            errors="coerce",
        )
        .fillna(
            0
        )
        .sum()
    )

    retry_calls = (
        pd.to_numeric(
            group[
                "retry_calls"
            ],
            errors="coerce",
        )
        .fillna(
            0
        )
        .sum()
    )

    claims_with_evidence = (
        group[
            "evidence_attribution_coverage"
        ]
        * group[
            "total_claims"
        ]
    ).fillna(
        0
    ).sum()

    total_claims = (
        pd.to_numeric(
            group[
                "total_claims"
            ],
            errors="coerce",
        )
        .fillna(
            0
        )
        .sum()
    )

    return pd.Series(
        {
            "runs": len(
                group
            ),
            "completion_rate": (
                completed.mean()
            ),
            "mean_turns": (
                group[
                    "turns_completed"
                ].mean()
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
            "mean_question_addressed_rate": (
                group[
                    "question_addressed_rate"
                ].mean()
            ),
            "mean_evidence_quality_score": (
                group[
                    "mean_evidence_quality_score"
                ].mean()
            ),
            "mean_reasoning_depth_score": (
                group[
                    "mean_reasoning_depth_score"
                ].mean()
            ),
            "policy_accuracy": (
                safe_div(
                    policy_correct,
                    policy_labelled,
                )
            ),
            "mean_focus_issue_coverage_rate": (
                group[
                    "focus_issue_coverage_rate"
                ].mean()
            ),
            "numerical_correction_trigger_rate": (
                safe_div(
                    correction_triggers,
                    verified_incorrect,
                )
            ),
            "mean_wall_seconds_per_run": (
                group[
                    "wall_seconds"
                ].mean()
            ),
            "mean_llm_latency_seconds_per_run": (
                group[
                    "llm_latency_seconds"
                ].mean()
            ),
            "mean_llm_calls_per_run": (
                group[
                    "llm_calls"
                ].mean()
            ),
            "mean_total_tokens_per_run": (
                group[
                    "total_tokens"
                ].mean()
            ),
            "mean_input_tokens_per_run": (
                group[
                    "input_tokens"
                ].mean()
            ),
            "mean_output_tokens_per_run": (
                group[
                    "output_tokens"
                ].mean()
            ),
            "retry_call_rate": (
                safe_div(
                    retry_calls,
                    total_llm_calls,
                )
            ),
        }
    )


def write_markdown_summary(
    *,
    condition_summary: pd.DataFrame,
    output_path: Path,
) -> None:
    display_columns = [
        "condition",
        "runs",
        "completion_rate",
        "supported_claim_rate",
        "unsupported_claim_rate",
        "evidence_attribution_coverage",
        "mean_question_addressed_rate",
        "mean_focus_issue_coverage_rate",
        "policy_accuracy",
        "numerical_correction_trigger_rate",
        "mean_llm_latency_seconds_per_run",
        "mean_total_tokens_per_run",
        "retry_call_rate",
    ]

    table = (
        condition_summary[
            display_columns
        ]
        .copy()
    )

    rate_columns = [
        "completion_rate",
        "supported_claim_rate",
        "unsupported_claim_rate",
        "evidence_attribution_coverage",
        "mean_question_addressed_rate",
        "mean_focus_issue_coverage_rate",
        "policy_accuracy",
        "numerical_correction_trigger_rate",
        "retry_call_rate",
    ]

    for column in rate_columns:
        table[
            column
        ] = table[
            column
        ].map(
            lambda value: (
                ""
                if pd.isna(
                    value
                )
                else f"{value:.3f}"
            )
        )

    table[
        "mean_llm_latency_seconds_per_run"
    ] = table[
        "mean_llm_latency_seconds_per_run"
    ].map(
        lambda value: (
            ""
            if pd.isna(
                value
            )
            else f"{value:.2f}"
        )
    )

    table[
        "mean_total_tokens_per_run"
    ] = table[
        "mean_total_tokens_per_run"
    ].map(
        lambda value: (
            ""
            if pd.isna(
                value
            )
            else f"{value:.1f}"
        )
    )

    headers = list(
        table.columns
    )

    markdown_lines = [
        "| "
        + " | ".join(
            headers
        )
        + " |",
        "| "
        + " | ".join(
            "---"
            for _ in headers
        )
        + " |",
    ]

    for row in table.itertuples(
        index=False,
        name=None,
    ):
        markdown_lines.append(
            "| "
            + " | ".join(
                str(
                    value
                )
                for value in row
            )
            + " |"
        )

    output_path.write_text(
        "# Northstar A/B/C/D Ablation Summary\n\n"
        + "\n".join(
            markdown_lines
        )
        + "\n\n"
        + "Notes:\n\n"
        + "- Rates are descriptive system-behaviour metrics.\n"
        + "- Policy accuracy uses only turns with an explicit expected-action label.\n"
        + "- Evidence attribution coverage is the proportion of assessed claims carrying at least one evidence identifier.\n"
        + "- Numerical correction trigger rate is computed only on turns with at least one deterministic incorrect result.\n"
        + "- LLM numerical concerns and deterministic numerical verification remain separate.\n"
        + "- With one run per condition/profile, these results are a first-pass ablation, not a robustness estimate.\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate Northstar A/B/C/D "
            "ablation result JSON files."
        )
    )

    parser.add_argument(
        "--results-dir",
        type=Path,
        default=(
            DEFAULT_RESULTS_DIR
        ),
    )

    parser.add_argument(
        "--tables-dir",
        type=Path,
        default=(
            DEFAULT_TABLES_DIR
        ),
    )

    args = parser.parse_args()

    results_dir = (
        args.results_dir.resolve()
    )

    tables_dir = (
        args.tables_dir.resolve()
    )

    paths = sorted(
        results_dir.glob(
            "*.json"
        )
    )

    if not paths:
        raise FileNotFoundError(
            "No ablation JSON files found in "
            f"{results_dir}"
        )

    print(
        "Found ablation runs:",
        len(
            paths
        ),
    )

    turn_rows: list[dict] = []
    run_rows: list[dict] = []

    for path in paths:
        payload = load_run(
            path
        )

        current_turn_rows = [
            make_turn_row(
                path=path,
                payload=payload,
                turn=turn,
            )
            for turn in payload[
                "turns"
            ]
        ]

        turn_rows.extend(
            current_turn_rows
        )

        run_rows.append(
            make_run_row(
                path=path,
                payload=payload,
                turn_rows=(
                    current_turn_rows
                ),
            )
        )

    turns_df = pd.DataFrame(
        turn_rows
    )

    runs_df = pd.DataFrame(
        run_rows
    )

    runs_df[
        "condition"
    ] = pd.Categorical(
        runs_df[
            "condition"
        ],
        categories=(
            CONDITION_ORDER
        ),
        ordered=True,
    )

    turns_df[
        "condition"
    ] = pd.Categorical(
        turns_df[
            "condition"
        ],
        categories=(
            CONDITION_ORDER
        ),
        ordered=True,
    )

    runs_df = runs_df.sort_values(
        [
            "condition",
            "analyst_profile",
            "timestamp_utc",
        ]
    ).reset_index(
        drop=True
    )

    turns_df = turns_df.sort_values(
        [
            "condition",
            "analyst_profile",
            "timestamp_utc",
            "turn_number",
        ]
    ).reset_index(
        drop=True
    )

    condition_summary = (
        runs_df
        .groupby(
            "condition",
            observed=True,
            sort=True,
        )
        .apply(
            summarise_group,
            include_groups=False,
        )
        .reset_index()
    )

    condition_profile_summary = (
        runs_df
        .groupby(
            [
                "condition",
                "analyst_profile",
            ],
            observed=True,
            sort=True,
        )
        .apply(
            summarise_group,
            include_groups=False,
        )
        .reset_index()
    )

    tables_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    runs_path = (
        tables_dir
        / "ablation_runs.csv"
    )

    turns_path = (
        tables_dir
        / "ablation_turns.csv"
    )

    condition_path = (
        tables_dir
        / "ablation_condition_summary.csv"
    )

    profile_path = (
        tables_dir
        / "ablation_condition_profile_summary.csv"
    )

    markdown_path = (
        tables_dir
        / "ablation_first_pass.md"
    )

    runs_df.to_csv(
        runs_path,
        index=False,
    )

    turns_df.to_csv(
        turns_path,
        index=False,
    )

    condition_summary.to_csv(
        condition_path,
        index=False,
    )

    condition_profile_summary.to_csv(
        profile_path,
        index=False,
    )

    write_markdown_summary(
        condition_summary=(
            condition_summary
        ),
        output_path=(
            markdown_path
        ),
    )

    print(
        "Saved:",
        runs_path.relative_to(
            PROJECT_ROOT
        ),
    )

    print(
        "Saved:",
        turns_path.relative_to(
            PROJECT_ROOT
        ),
    )

    print(
        "Saved:",
        condition_path.relative_to(
            PROJECT_ROOT
        ),
    )

    print(
        "Saved:",
        profile_path.relative_to(
            PROJECT_ROOT
        ),
    )

    print(
        "Saved:",
        markdown_path.relative_to(
            PROJECT_ROOT
        ),
    )

    print()
    print(
        condition_summary[
            [
                "condition",
                "runs",
                "completion_rate",
                "supported_claim_rate",
                "unsupported_claim_rate",
                "evidence_attribution_coverage",
                "policy_accuracy",
                "mean_total_tokens_per_run",
            ]
        ].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()
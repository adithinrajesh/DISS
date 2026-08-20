from __future__ import annotations

import argparse
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_RESULTS_DIR = (
    PROJECT_ROOT
    / "evaluation"
    / "results"
    / "ablation"
)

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

RETRIEVAL_SOURCE = (
    PROJECT_ROOT
    / "evaluation"
    / "results"
    / "northstar_retrieval_comparison.csv"
)

POLICY_SOURCE = (
    PROJECT_ROOT
    / "evaluation"
    / "results"
    / "policy"
    / "policy_state_evaluation.json"
)

NUMERICAL_SOURCE = (
    PROJECT_ROOT
    / "evaluation"
    / "results"
    / "numerical"
    / "numerical_verification_evaluation.json"
)

TABLES_DIR = (
    PROJECT_ROOT
    / "evaluation"
    / "tables"
)

ROBUSTNESS_RESULTS_DIR = (
    PROJECT_ROOT
    / "evaluation"
    / "results"
    / "robustness"
)

EFFICIENCY_RESULTS_DIR = (
    PROJECT_ROOT
    / "evaluation"
    / "results"
    / "efficiency"
)

FAILURE_RESULTS_DIR = (
    PROJECT_ROOT
    / "evaluation"
    / "results"
    / "failures"
)

RETRIEVAL_RESULTS_DIR = (
    PROJECT_ROOT
    / "evaluation"
    / "results"
    / "retrieval"
)

CONDITION_ORDER = ["A", "B", "C", "D"]

ROBUSTNESS_PROFILES = [
    "strong_evidence",
    "numerically_inaccurate",
    "contradictory",
    "mixed_quality",
]

RETRIEVAL_CONDITIONS = {"B", "C", "D"}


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


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(
        path.read_text(encoding="utf-8")
    )
    if not isinstance(payload, dict):
        raise TypeError(
            f"Expected JSON object: {path}"
        )
    return payload


def primary_runs(
    runs: pd.DataFrame,
) -> pd.DataFrame:
    required = {
        "run_id",
        "source_file",
        "condition",
        "analyst_profile",
        "timestamp_utc",
    }
    missing = required - set(runs.columns)
    if missing:
        raise ValueError(
            "ablation_runs.csv missing columns: "
            + ", ".join(sorted(missing))
        )

    frame = runs.copy()
    frame["_timestamp"] = pd.to_datetime(
        frame["timestamp_utc"],
        utc=True,
        errors="coerce",
    )

    if frame["_timestamp"].isna().any():
        raise ValueError(
            "One or more ablation timestamps could not be parsed."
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
            "Expected balanced primary design of seven "
            f"profiles per condition, got {counts}."
        )

    return frame


def numeric_series(
    frame: pd.DataFrame,
    column: str,
) -> pd.Series:
    return pd.to_numeric(
        frame[column],
        errors="coerce",
    )


def stat_block(
    frame: pd.DataFrame,
    column: str,
    prefix: str,
) -> dict[str, float | None]:
    values = numeric_series(
        frame,
        column,
    ).dropna()

    if values.empty:
        return {
            f"{prefix}_mean": None,
            f"{prefix}_std": None,
            f"{prefix}_min": None,
            f"{prefix}_max": None,
        }

    return {
        f"{prefix}_mean": float(
            values.mean()
        ),
        f"{prefix}_std": (
            float(values.std(ddof=1))
            if len(values) > 1
            else 0.0
        ),
        f"{prefix}_min": float(
            values.min()
        ),
        f"{prefix}_max": float(
            values.max()
        ),
    }


def robustness_tables(
    runs: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
]:
    subset = runs[
        runs["analyst_profile"].isin(
            ROBUSTNESS_PROFILES
        )
    ].copy()

    combo_counts = (
        subset.groupby(
            [
                "condition",
                "analyst_profile",
            ]
        )["run_id"]
        .count()
        .reset_index(
            name="runs"
        )
    )

    expected_rows = (
        len(CONDITION_ORDER)
        * len(ROBUSTNESS_PROFILES)
    )

    if len(combo_counts) != expected_rows:
        raise ValueError(
            "Robustness subset does not contain every "
            "condition/profile combination."
        )

    wrong = combo_counts[
        combo_counts["runs"] != 5
    ]

    if not wrong.empty:
        details = wrong.to_dict(
            orient="records"
        )
        raise ValueError(
            "Expected five observations for every "
            "robustness condition/profile pair. "
            f"Unexpected counts: {details}"
        )

    profile_rows: list[dict[str, Any]] = []

    for (
        condition,
        profile,
    ), group in subset.groupby(
        [
            "condition",
            "analyst_profile",
        ],
        sort=False,
    ):
        completed = group[
            "simulation_complete"
        ].map(as_bool)

        row: dict[str, Any] = {
            "condition": condition,
            "analyst_profile": profile,
            "runs": len(group),
            "completion_rate": float(
                completed.mean()
            ),
            "failure_rate": float(
                1.0 - completed.mean()
            ),
        }

        for column, prefix in [
            (
                "turns_completed",
                "turns",
            ),
            (
                "supported_claim_rate",
                "supported_claim_rate",
            ),
            (
                "evidence_attribution_coverage",
                "evidence_attribution_coverage",
            ),
            (
                "focus_issue_coverage_rate",
                "focus_issue_coverage_rate",
            ),
            (
                "llm_latency_seconds",
                "llm_latency_seconds",
            ),
            (
                "total_tokens",
                "total_tokens",
            ),
            (
                "retry_call_rate",
                "retry_call_rate",
            ),
        ]:
            row.update(
                stat_block(
                    group,
                    column,
                    prefix,
                )
            )

        profile_rows.append(row)

    by_profile = pd.DataFrame(
        profile_rows
    )

    condition_rows: list[
        dict[str, Any]
    ] = []

    for condition in CONDITION_ORDER:
        group = subset[
            subset["condition"]
            == condition
        ]

        completed = group[
            "simulation_complete"
        ].map(as_bool)

        row = {
            "condition": condition,
            "runs": len(group),
            "profiles": int(
                group[
                    "analyst_profile"
                ].nunique()
            ),
            "runs_per_profile": 5,
            "completion_rate": float(
                completed.mean()
            ),
            "failure_rate": float(
                1.0 - completed.mean()
            ),
        }

        for column, prefix in [
            (
                "turns_completed",
                "turns",
            ),
            (
                "supported_claim_rate",
                "supported_claim_rate",
            ),
            (
                "evidence_attribution_coverage",
                "evidence_attribution_coverage",
            ),
            (
                "focus_issue_coverage_rate",
                "focus_issue_coverage_rate",
            ),
            (
                "llm_latency_seconds",
                "llm_latency_seconds",
            ),
            (
                "total_tokens",
                "total_tokens",
            ),
            (
                "retry_call_rate",
                "retry_call_rate",
            ),
        ]:
            row.update(
                stat_block(
                    group,
                    column,
                    prefix,
                )
            )

        verified_incorrect = (
            numeric_series(
                group,
                "verified_incorrect_turns",
            )
            .fillna(0)
            .sum()
        )

        triggered = (
            numeric_series(
                group,
                "numerical_correction_trigger_turns",
            )
            .fillna(0)
            .sum()
        )

        row[
            "verified_incorrect_turns"
        ] = int(
            verified_incorrect
        )

        row[
            "numerical_correction_trigger_rate"
        ] = safe_div(
            triggered,
            verified_incorrect,
        )

        condition_rows.append(row)

    by_condition = pd.DataFrame(
        condition_rows
    )

    return (
        by_condition,
        by_profile,
    )


def efficiency_table(
    runs: pd.DataFrame,
    turns: pd.DataFrame,
    primary: pd.DataFrame,
) -> pd.DataFrame:
    primary_ids = set(
        primary["run_id"].astype(str)
    )

    primary_runs_frame = runs[
        runs["run_id"].astype(str).isin(
            primary_ids
        )
    ].copy()

    primary_turns = turns[
        turns["run_id"].astype(str).isin(
            primary_ids
        )
    ].copy()

    rows: list[dict[str, Any]] = []

    for condition in CONDITION_ORDER:
        run_group = primary_runs_frame[
            primary_runs_frame["condition"]
            == condition
        ]

        turn_group = primary_turns[
            primary_turns["condition"]
            == condition
        ]

        total_calls = (
            numeric_series(
                turn_group,
                "llm_calls",
            )
            .fillna(0)
            .sum()
        )

        successful_calls = (
            numeric_series(
                turn_group,
                "successful_llm_calls",
            )
            .fillna(0)
            .sum()
        )

        failed_calls = (
            total_calls
            - successful_calls
        )

        row: dict[str, Any] = {
            "condition": condition,
            "primary_runs": len(
                run_group
            ),
            "turns": len(
                turn_group
            ),
            "mean_wall_seconds_per_turn": float(
                numeric_series(
                    turn_group,
                    "wall_seconds",
                ).mean()
            ),
            "mean_llm_latency_seconds_per_turn": float(
                numeric_series(
                    turn_group,
                    "llm_latency_seconds",
                ).mean()
            ),
            "mean_input_tokens_per_turn": float(
                numeric_series(
                    turn_group,
                    "input_tokens",
                ).mean()
            ),
            "mean_output_tokens_per_turn": float(
                numeric_series(
                    turn_group,
                    "output_tokens",
                ).mean()
            ),
            "mean_total_tokens_per_turn": float(
                numeric_series(
                    turn_group,
                    "total_tokens",
                ).mean()
            ),
            "provider_call_failure_rate": (
                safe_div(
                    failed_calls,
                    total_calls,
                )
            ),
            "api_cost_estimate": None,
            "api_cost_note": (
                "Not reported because exact historical "
                "pricing was not reconstructed."
            ),
        }

        for column, prefix in [
            (
                "wall_seconds",
                "session_wall_seconds",
            ),
            (
                "llm_latency_seconds",
                "session_llm_latency_seconds",
            ),
            (
                "input_tokens",
                "session_input_tokens",
            ),
            (
                "output_tokens",
                "session_output_tokens",
            ),
            (
                "total_tokens",
                "session_total_tokens",
            ),
            (
                "llm_calls",
                "session_llm_calls",
            ),
        ]:
            row.update(
                stat_block(
                    run_group,
                    column,
                    prefix,
                )
            )

        rows.append(row)

    return pd.DataFrame(rows)


def retrieval_table() -> pd.DataFrame:
    if not RETRIEVAL_SOURCE.exists():
        raise FileNotFoundError(
            f"Missing retrieval result: {RETRIEVAL_SOURCE}"
        )

    frame = pd.read_csv(
        RETRIEVAL_SOURCE
    )

    expected = {
        "retriever",
        "query_count",
        "mrr",
        "recall_at_1",
        "recall_at_3",
        "recall_at_5",
        "success_at_1",
        "success_at_3",
        "success_at_5",
    }

    missing = expected - set(
        frame.columns
    )

    if missing:
        raise ValueError(
            "Retrieval comparison CSV missing columns: "
            + ", ".join(
                sorted(missing)
            )
        )

    return frame


def normalized_question(
    value: str,
) -> str:
    return re.sub(
        r"\s+",
        " ",
        value.strip().lower(),
    )


def provider_failure_kind(
    call: dict[str, Any],
) -> str:
    error_type = str(
        call.get(
            "error_type",
            "",
        )
    ).lower()

    message = str(
        call.get(
            "error_message",
            "",
        )
    ).lower()

    if any(
        token in error_type
        for token in [
            "timeout",
            "rate",
            "connection",
            "apierror",
            "apistatus",
        ]
    ):
        return "api_timeout_or_failure"

    if any(
        token in message
        for token in [
            "timeout",
            "rate limit",
            "connection",
        ]
    ):
        return "api_timeout_or_failure"

    if any(
        token in error_type
        for token in [
            "validationerror",
            "jsondecode",
            "valueerror",
        ]
    ):
        return "malformed_structured_response"

    if any(
        token in message
        for token in [
            "invalid json",
            "eof while parsing",
            "structured",
            "parse",
        ]
    ):
        return "malformed_structured_response"

    return "other_provider_failure"


def claim_text(
    claim: dict[str, Any],
) -> str:
    return str(
        claim.get(
            "claim_text",
            claim.get(
                "text",
                "",
            ),
        )
    )


def raw_failure_events(
    *,
    results_dir: Path,
    runs: pd.DataFrame,
    primary: pd.DataFrame,
) -> pd.DataFrame:
    primary_ids = set(
        primary["run_id"].astype(str)
    )

    known_runs = {
        str(row["source_file"]): {
            "run_id": str(
                row["run_id"]
            ),
            "condition": str(
                row["condition"]
            ),
            "analyst_profile": str(
                row["analyst_profile"]
            ),
        }
        for _, row in runs.iterrows()
    }

    events: list[dict[str, Any]] = []

    for source_file, metadata in (
        known_runs.items()
    ):
        path = (
            results_dir
            / source_file
        )

        if not path.exists():
            continue

        payload = read_json(path)
        run_id = metadata["run_id"]
        condition = metadata[
            "condition"
        ]
        profile = metadata[
            "analyst_profile"
        ]
        is_primary = (
            run_id in primary_ids
        )

        seen_questions: set[str] = set()

        for turn in payload.get(
            "turns",
            [],
        ):
            turn_number = turn.get(
                "turn_number"
            )

            evidence_ids = list(
                turn.get(
                    "assessment_evidence_ids",
                    [],
                )
            )

            if (
                condition
                in RETRIEVAL_CONDITIONS
                and not evidence_ids
            ):
                events.append(
                    {
                        "run_id": run_id,
                        "condition": condition,
                        "analyst_profile": profile,
                        "turn_number": turn_number,
                        "is_primary": is_primary,
                        "failure_type": (
                            "retrieval_miss"
                        ),
                        "measurement_status": (
                            "observed_proxy"
                        ),
                        "example": (
                            "No assessment evidence "
                            "was returned for this turn."
                        ),
                    }
                )

            assessment = turn.get(
                "assessment",
                {},
            )

            for claim in assessment.get(
                "claims",
                [],
            ):
                status = str(
                    claim.get(
                        "status",
                        "",
                    )
                )

                if status == "unsupported":
                    events.append(
                        {
                            "run_id": run_id,
                            "condition": condition,
                            "analyst_profile": profile,
                            "turn_number": turn_number,
                            "is_primary": is_primary,
                            "failure_type": (
                                "unsupported_assessed_learner_claim"
                            ),
                            "measurement_status": (
                                "assessor_label"
                            ),
                            "example": claim_text(
                                claim
                            ),
                        }
                    )

                evidence_chunk_ids = list(
                    claim.get(
                        "evidence_chunk_ids",
                        [],
                    )
                )

                if (
                    condition
                    in RETRIEVAL_CONDITIONS
                    and not evidence_chunk_ids
                ):
                    events.append(
                        {
                            "run_id": run_id,
                            "condition": condition,
                            "analyst_profile": profile,
                            "turn_number": turn_number,
                            "is_primary": is_primary,
                            "failure_type": (
                                "evidence_attribution_failure"
                            ),
                            "measurement_status": (
                                "proxy"
                            ),
                            "example": claim_text(
                                claim
                            ),
                        }
                    )

            next_question = str(
                turn.get(
                    "next_question",
                    "",
                )
            ).strip()

            if next_question:
                normalized = (
                    normalized_question(
                        next_question
                    )
                )

                if normalized in seen_questions:
                    events.append(
                        {
                            "run_id": run_id,
                            "condition": condition,
                            "analyst_profile": profile,
                            "turn_number": turn_number,
                            "is_primary": is_primary,
                            "failure_type": (
                                "repeated_redundant_question"
                            ),
                            "measurement_status": (
                                "exact_text_proxy"
                            ),
                            "example": next_question,
                        }
                    )
                else:
                    seen_questions.add(
                        normalized
                    )

            for result in turn.get(
                "deterministic_numerical_results",
                [],
            ):
                if (
                    str(
                        result.get(
                            "status",
                            "",
                        )
                    )
                    == "unverifiable"
                ):
                    events.append(
                        {
                            "run_id": run_id,
                            "condition": condition,
                            "analyst_profile": profile,
                            "turn_number": turn_number,
                            "is_primary": is_primary,
                            "failure_type": (
                                "unverifiable_numerical_claim"
                            ),
                            "measurement_status": (
                                "observed"
                            ),
                            "example": str(
                                result.get(
                                    "claim_text",
                                    result.get(
                                        "explanation",
                                        "",
                                    ),
                                )
                            ),
                        }
                    )

            calls = (
                turn.get(
                    "efficiency",
                    {},
                ).get(
                    "calls",
                    [],
                )
            )

            for call in calls:
                if call.get(
                    "success"
                ) is True:
                    continue

                failure_type = (
                    provider_failure_kind(
                        call
                    )
                )

                events.append(
                    {
                        "run_id": run_id,
                        "condition": condition,
                        "analyst_profile": profile,
                        "turn_number": turn_number,
                        "is_primary": is_primary,
                        "failure_type": failure_type,
                        "measurement_status": (
                            "observed"
                        ),
                        "example": str(
                            call.get(
                                "error_message",
                                call.get(
                                    "error_type",
                                    "",
                                ),
                            )
                        )[:300],
                    }
                )

    return pd.DataFrame(events)


def policy_failure_counts() -> dict[str, Any]:
    if not POLICY_SOURCE.exists():
        return {
            "incorrect_state_transition": (
                None,
                None,
            ),
            "inappropriate_next_action": (
                None,
                None,
            ),
        }

    payload = read_json(
        POLICY_SOURCE
    )

    action_cases = list(
        payload.get(
            "action_cases",
            [],
        )
    )
    transition_cases = list(
        payload.get(
            "transition_cases",
            [],
        )
    )

    strict = [
        item
        for item in action_cases
        if not item.get(
            "ambiguous",
            False,
        )
    ]

    action_failures = sum(
        not bool(
            item.get(
                "case_pass",
                False,
            )
        )
        for item in strict
    )

    transition_failures = sum(
        not bool(
            item.get(
                "case_pass",
                False,
            )
        )
        for item in transition_cases
    )

    return {
        "incorrect_state_transition": (
            transition_failures,
            len(transition_cases),
        ),
        "inappropriate_next_action": (
            action_failures,
            len(strict),
        ),
    }


def numerical_failure_count() -> tuple[
    int | None,
    int | None,
]:
    if not NUMERICAL_SOURCE.exists():
        return (
            None,
            None,
        )

    payload = read_json(
        NUMERICAL_SOURCE
    )

    cases = list(
        payload.get(
            "cases",
            [],
        )
    )

    failures = sum(
        not bool(
            item.get(
                "classification_correct",
                False,
            )
        )
        for item in cases
    )

    return (
        failures,
        len(cases),
    )


def first_example(
    events: pd.DataFrame,
    failure_type: str,
) -> str:
    if events.empty:
        return ""

    subset = events[
        events["failure_type"]
        == failure_type
    ]

    if subset.empty:
        return ""

    primary_subset = subset[
        subset["is_primary"].map(
            as_bool
        )
    ]

    source = (
        primary_subset
        if not primary_subset.empty
        else subset
    )

    return str(
        source.iloc[0][
            "example"
        ]
    )[:300]


def failure_taxonomy(
    *,
    events: pd.DataFrame,
    primary_turns: pd.DataFrame,
) -> pd.DataFrame:
    policy_counts = (
        policy_failure_counts()
    )

    numerical_failures, numerical_total = (
        numerical_failure_count()
    )

    primary_events = (
        events[
            events["is_primary"].map(
                as_bool
            )
        ]
        if not events.empty
        else events
    )

    retrieval_turns = primary_turns[
        primary_turns["condition"].isin(
            RETRIEVAL_CONDITIONS
        )
    ]

    retrieval_claims = int(
        numeric_series(
            retrieval_turns,
            "total_claims",
        )
        .fillna(0)
        .sum()
    )

    deterministic_results = int(
        numeric_series(
            primary_turns,
            "deterministic_numerical_result_count",
        )
        .fillna(0)
        .sum()
    )

    provider_calls = int(
        numeric_series(
            primary_turns,
            "llm_calls",
        )
        .fillna(0)
        .sum()
    )

    run_count = int(
        primary_turns[
            "run_id"
        ].nunique()
    )

    specifications = [
        {
            "failure_type": "retrieval_miss",
            "measurement_status": (
                "observed_proxy"
            ),
            "denominator": len(
                retrieval_turns
            ),
            "unit": "retrieval-enabled turns",
            "likely_source": (
                "retrieval pipeline"
            ),
            "note": (
                "Proxy defined as a retrieval-enabled "
                "turn with zero assessment evidence."
            ),
        },
        {
            "failure_type": (
                "irrelevant_retrieved_evidence"
            ),
            "measurement_status": (
                "not_independently_measured"
            ),
            "denominator": None,
            "unit": "",
            "likely_source": (
                "retrieval ranking"
            ),
            "note": (
                "A separate human/gold relevance label "
                "for ablation-turn evidence was not collected."
            ),
        },
        {
            "failure_type": (
                "unsupported_generated_claim"
            ),
            "measurement_status": (
                "not_independently_measured"
            ),
            "denominator": None,
            "unit": "",
            "likely_source": (
                "question generation / grounding"
            ),
            "note": (
                "Ablation claim labels describe scripted analyst "
                "answers, not factual claims generated inside "
                "committee questions. System-generated claim "
                "support therefore lacks an independent gold label."
            ),
        },
        {
            "failure_type": (
                "evidence_attribution_failure"
            ),
            "measurement_status": (
                "proxy"
            ),
            "denominator": retrieval_claims,
            "unit": (
                "claims in retrieval-enabled conditions"
            ),
            "likely_source": (
                "evidence attribution / assessor"
            ),
            "note": (
                "Proxy counts claims with no evidence IDs. "
                "Not every unattributed claim necessarily "
                "requires a citation."
            ),
        },
        {
            "failure_type": (
                "assessor_misclassification"
            ),
            "measurement_status": (
                "not_independently_measured"
            ),
            "denominator": None,
            "unit": "",
            "likely_source": (
                "LLM assessor"
            ),
            "note": (
                "Would require independent gold labels; "
                "self-assessment cannot establish this reliably."
            ),
        },
        {
            "failure_type": (
                "incorrect_state_transition"
            ),
            "measurement_status": (
                "controlled_test"
            ),
            "denominator": (
                policy_counts[
                    "incorrect_state_transition"
                ][1]
            ),
            "unit": (
                "controlled transition cases"
            ),
            "likely_source": (
                "deterministic state engine"
            ),
            "note": (
                "Measured on the controlled policy/state test set."
            ),
        },
        {
            "failure_type": (
                "inappropriate_next_action"
            ),
            "measurement_status": (
                "controlled_test"
            ),
            "denominator": (
                policy_counts[
                    "inappropriate_next_action"
                ][1]
            ),
            "unit": (
                "strict controlled action cases"
            ),
            "likely_source": (
                "deterministic next-action policy"
            ),
            "note": (
                "Ambiguous policy fixture excluded."
            ),
        },
        {
            "failure_type": (
                "repeated_redundant_question"
            ),
            "measurement_status": (
                "exact_text_proxy"
            ),
            "denominator": len(
                primary_turns
            ),
            "unit": "primary turns",
            "likely_source": (
                "question generation"
            ),
            "note": (
                "Only exact normalized question repetition "
                "is detected; semantic redundancy is not."
            ),
        },
        {
            "failure_type": (
                "weak_follow_up_question"
            ),
            "measurement_status": (
                "not_independently_measured"
            ),
            "denominator": None,
            "unit": "",
            "likely_source": (
                "question generation"
            ),
            "note": (
                "No independent question-quality gold label "
                "was collected. Scripted answer alignment is "
                "not a valid substitute."
            ),
        },
        {
            "failure_type": (
                "numerical_extraction_failure"
            ),
            "measurement_status": (
                "not_independently_measured"
            ),
            "denominator": None,
            "unit": "",
            "likely_source": (
                "LLM numerical-claim extractor"
            ),
            "note": (
                "Controlled numerical evaluation begins from "
                "structured claims and therefore isolates the verifier."
            ),
        },
        {
            "failure_type": (
                "numerical_verification_failure"
            ),
            "measurement_status": (
                "controlled_test"
            ),
            "denominator": (
                numerical_total
            ),
            "unit": (
                "controlled numerical cases"
            ),
            "likely_source": (
                "deterministic numerical verifier"
            ),
            "note": (
                "Failure means actual verifier status "
                "did not match expected status."
            ),
        },
        {
            "failure_type": (
                "unverifiable_numerical_claim"
            ),
            "measurement_status": (
                "observed"
            ),
            "denominator": (
                deterministic_results
            ),
            "unit": (
                "deterministic numerical results"
            ),
            "likely_source": (
                "unsupported metric, period or unit"
            ),
            "note": (
                "Unverifiable is a valid verifier outcome, "
                "not automatically a system defect."
            ),
        },
        {
            "failure_type": (
                "api_timeout_or_failure"
            ),
            "measurement_status": (
                "observed"
            ),
            "denominator": provider_calls,
            "unit": "LLM provider call records",
            "likely_source": (
                "provider / network"
            ),
            "note": (
                "Count uses failed call records attached "
                "to the balanced primary runs."
            ),
        },
        {
            "failure_type": (
                "malformed_structured_response"
            ),
            "measurement_status": (
                "observed"
            ),
            "denominator": provider_calls,
            "unit": "LLM provider call records",
            "likely_source": (
                "LLM structured generation / parsing"
            ),
            "note": (
                "Includes structured parse/validation failures "
                "recorded in primary-run call logs."
            ),
        },
        {
            "failure_type": (
                "calibration_ml_limitation"
            ),
            "measurement_status": (
                "documented_limitation"
            ),
            "denominator": None,
            "unit": "",
            "likely_source": (
                "auxiliary ML subsystem"
            ),
            "note": (
                "Calibration is evaluated separately; "
                "this is not an ablation-run event."
            ),
        },
        {
            "failure_type": (
                "out_of_distribution_ml_input"
            ),
            "measurement_status": (
                "not_independently_measured"
            ),
            "denominator": None,
            "unit": "",
            "likely_source": (
                "auxiliary ML subsystem"
            ),
            "note": (
                "No dedicated OOD benchmark was run."
            ),
        },
    ]

    event_counts = (
        primary_events[
            "failure_type"
        ].value_counts()
        if not primary_events.empty
        else pd.Series(dtype=int)
    )

    rows: list[dict[str, Any]] = []

    for item in specifications:
        failure_type = str(
            item["failure_type"]
        )

        if failure_type == (
            "incorrect_state_transition"
        ):
            count = policy_counts[
                failure_type
            ][0]
        elif failure_type == (
            "inappropriate_next_action"
        ):
            count = policy_counts[
                failure_type
            ][0]
        elif failure_type == (
            "numerical_verification_failure"
        ):
            count = numerical_failures
        elif item[
            "measurement_status"
        ] in {
            "not_independently_measured",
            "documented_limitation",
        }:
            count = None
        else:
            count = int(
                event_counts.get(
                    failure_type,
                    0,
                )
            )

        denominator = item[
            "denominator"
        ]

        rate = (
            safe_div(
                count,
                denominator,
            )
            if (
                count is not None
                and denominator is not None
            )
            else None
        )

        rows.append(
            {
                "failure_type": failure_type,
                "measurement_status": (
                    item[
                        "measurement_status"
                    ]
                ),
                "count": count,
                "rate": rate,
                "denominator": denominator,
                "unit": item["unit"],
                "example": first_example(
                    primary_events,
                    failure_type,
                ),
                "likely_source": (
                    item[
                        "likely_source"
                    ]
                ),
                "interpretation_note": (
                    item["note"]
                ),
                "primary_ablation_runs": (
                    run_count
                ),
            }
        )

    return pd.DataFrame(rows)


def md_number(
    value: Any,
) -> str:
    if value is None:
        return "n/a"

    try:
        if pd.isna(value):
            return "n/a"
    except TypeError:
        pass

    if isinstance(
        value,
        (float,),
    ):
        return f"{value:.3f}"

    return str(value)


def write_simple_markdown(
    *,
    path: Path,
    title: str,
    frame: pd.DataFrame,
    columns: list[
        tuple[str, str]
    ],
    notes: list[str],
) -> None:
    headers = [
        label
        for _, label in columns
    ]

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
        values = [
            md_number(
                row[column]
            )
            for column, _ in columns
        ]

        lines.append(
            "| "
            + " | ".join(values)
            + " |"
        )

    if notes:
        lines.extend(
            [
                "",
                "Notes:",
                "",
            ]
        )

        for note in notes:
            lines.append(
                f"- {note}"
            )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def write_json(
    path: Path,
    payload: dict[str, Any],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            payload,
            indent=2,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate Northstar robustness, efficiency, "
            "retrieval and failure-analysis outputs from "
            "existing evaluation artefacts."
        )
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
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

    results_dir = args.results_dir
    runs_path = args.runs_csv
    turns_path = args.turns_csv

    for name, value in [
        ("results_dir", results_dir),
        ("runs_csv", runs_path),
        ("turns_csv", turns_path),
    ]:
        if not value.is_absolute():
            resolved = (
                PROJECT_ROOT
                / value
            ).resolve()
            if name == "results_dir":
                results_dir = resolved
            elif name == "runs_csv":
                runs_path = resolved
            else:
                turns_path = resolved

    runs = pd.read_csv(
        runs_path
    )
    turns = pd.read_csv(
        turns_path
    )

    if len(runs) != 92:
        raise ValueError(
            "Expected 92 aggregated ablation/robustness runs "
            f"at this stage, found {len(runs)}."
        )

    primary = primary_runs(
        runs
    )

    (
        robustness_condition,
        robustness_profile,
    ) = robustness_tables(
        runs
    )

    efficiency = efficiency_table(
        runs,
        turns,
        primary,
    )

    retrieval = retrieval_table()

    events = raw_failure_events(
        results_dir=results_dir,
        runs=runs,
        primary=primary,
    )

    primary_ids = set(
        primary["run_id"].astype(str)
    )

    primary_turns = turns[
        turns["run_id"].astype(str).isin(
            primary_ids
        )
    ].copy()

    failures = failure_taxonomy(
        events=events,
        primary_turns=primary_turns,
    )

    for directory in [
        TABLES_DIR,
        ROBUSTNESS_RESULTS_DIR,
        EFFICIENCY_RESULTS_DIR,
        FAILURE_RESULTS_DIR,
        RETRIEVAL_RESULTS_DIR,
    ]:
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    robustness_condition.to_csv(
        TABLES_DIR
        / "robustness_summary.csv",
        index=False,
    )

    robustness_profile.to_csv(
        TABLES_DIR
        / "robustness_by_profile.csv",
        index=False,
    )

    efficiency.to_csv(
        TABLES_DIR
        / "efficiency_summary.csv",
        index=False,
    )

    retrieval.to_csv(
        TABLES_DIR
        / "retrieval_metrics.csv",
        index=False,
    )

    failures.to_csv(
        TABLES_DIR
        / "failure_taxonomy.csv",
        index=False,
    )

    events.to_csv(
        FAILURE_RESULTS_DIR
        / "failure_events.csv",
        index=False,
    )

    primary.to_csv(
        ROBUSTNESS_RESULTS_DIR
        / "primary_28_run_selection.csv",
        index=False,
    )

    write_json(
        ROBUSTNESS_RESULTS_DIR
        / "robustness_summary.json",
        {
            "metadata": {
                "timestamp_utc": (
                    datetime.now(
                        UTC
                    ).isoformat()
                ),
                "selected_profiles": (
                    ROBUSTNESS_PROFILES
                ),
                "observations_per_condition_profile": 5,
                "condition_runs": 20,
                "interpretation": (
                    "Descriptive repeated-run variation only; "
                    "not statistical proof beyond this sample."
                ),
            },
            "by_condition": (
                robustness_condition.where(
                    pd.notna(
                        robustness_condition
                    ),
                    None,
                ).to_dict(
                    orient="records"
                )
            ),
            "by_profile": (
                robustness_profile.where(
                    pd.notna(
                        robustness_profile
                    ),
                    None,
                ).to_dict(
                    orient="records"
                )
            ),
        },
    )

    write_json(
        EFFICIENCY_RESULTS_DIR
        / "efficiency_summary.json",
        {
            "metadata": {
                "timestamp_utc": (
                    datetime.now(
                        UTC
                    ).isoformat()
                ),
                "balanced_primary_runs": 28,
                "cost_estimate": (
                    "omitted because exact historical "
                    "pricing was not reconstructed"
                ),
            },
            "conditions": (
                efficiency.where(
                    pd.notna(
                        efficiency
                    ),
                    None,
                ).to_dict(
                    orient="records"
                )
            ),
        },
    )

    write_json(
        FAILURE_RESULTS_DIR
        / "failure_taxonomy.json",
        {
            "metadata": {
                "timestamp_utc": (
                    datetime.now(
                        UTC
                    ).isoformat()
                ),
                "balanced_primary_runs": 28,
                "important": (
                    "Rows explicitly marked proxy or "
                    "not_independently_measured must not "
                    "be presented as independently verified "
                    "error rates."
                ),
            },
            "taxonomy": (
                failures.where(
                    pd.notna(failures),
                    None,
                ).to_dict(
                    orient="records"
                )
            ),
        },
    )

    retrieval.to_csv(
        RETRIEVAL_RESULTS_DIR
        / "retrieval_metrics.csv",
        index=False,
    )

    write_simple_markdown(
        path=TABLES_DIR
        / "robustness_summary.md",
        title=(
            "Northstar robustness summary"
        ),
        frame=robustness_condition,
        columns=[
            (
                "condition",
                "Condition",
            ),
            (
                "runs",
                "Runs",
            ),
            (
                "completion_rate",
                "Completion",
            ),
            (
                "turns_mean",
                "Mean turns",
            ),
            (
                "turns_std",
                "SD turns",
            ),
            (
                "evidence_attribution_coverage_mean",
                "Mean evidence attribution",
            ),
            (
                "focus_issue_coverage_rate_mean",
                "Mean issue coverage",
            ),
            (
                "llm_latency_seconds_mean",
                "Mean session LLM latency (s)",
            ),
            (
                "total_tokens_mean",
                "Mean total tokens",
            ),
        ],
        notes=[
            (
                "Four selected diagnostic profiles were "
                "repeated, with five observations per "
                "condition/profile."
            ),
            (
                "Results are descriptive variation estimates, "
                "not statistical proof."
            ),
        ],
    )

    write_simple_markdown(
        path=TABLES_DIR
        / "efficiency_summary.md",
        title=(
            "Northstar efficiency summary"
        ),
        frame=efficiency,
        columns=[
            (
                "condition",
                "Condition",
            ),
            (
                "primary_runs",
                "Runs",
            ),
            (
                "mean_llm_latency_seconds_per_turn",
                "Mean LLM latency/turn (s)",
            ),
            (
                "session_llm_latency_seconds_mean",
                "Mean LLM latency/session (s)",
            ),
            (
                "mean_total_tokens_per_turn",
                "Mean tokens/turn",
            ),
            (
                "session_total_tokens_mean",
                "Mean tokens/session",
            ),
            (
                "provider_call_failure_rate",
                "Provider call failure rate",
            ),
        ],
        notes=[
            (
                "Uses the balanced 28-run first-pass design."
            ),
            (
                "API cost is omitted because exact historical "
                "pricing was not reconstructed reliably."
            ),
        ],
    )

    write_simple_markdown(
        path=TABLES_DIR
        / "retrieval_metrics.md",
        title=(
            "Northstar retrieval development comparison"
        ),
        frame=retrieval,
        columns=[
            (
                "retriever",
                "Retriever",
            ),
            (
                "query_count",
                "Queries",
            ),
            (
                "mrr",
                "MRR",
            ),
            (
                "recall_at_1",
                "Recall@1",
            ),
            (
                "recall_at_3",
                "Recall@3",
            ),
            (
                "recall_at_5",
                "Recall@5",
            ),
            (
                "success_at_1",
                "Success@1",
            ),
            (
                "success_at_5",
                "Success@5",
            ),
        ],
        notes=[
            (
                "These are development results on 10 "
                "Northstar queries and must not be described "
                "as an unbiased final benchmark."
            ),
        ],
    )

    write_simple_markdown(
        path=TABLES_DIR
        / "failure_taxonomy.md",
        title=(
            "Northstar failure taxonomy"
        ),
        frame=failures,
        columns=[
            (
                "failure_type",
                "Failure type",
            ),
            (
                "measurement_status",
                "Measurement",
            ),
            (
                "count",
                "Count",
            ),
            (
                "rate",
                "Rate",
            ),
            (
                "unit",
                "Denominator unit",
            ),
            (
                "likely_source",
                "Likely source",
            ),
        ],
        notes=[
            (
                "Proxy and not-independently-measured rows "
                "must be interpreted cautiously."
            ),
            (
                "The summary uses the balanced primary "
                "28-run ablation where applicable."
            ),
        ],
    )

    print(
        "Remaining analysis outputs complete"
    )
    print(
        "Robustness runs analyzed: 80 "
        "(4 conditions x 4 profiles x 5 observations)"
    )
    print(
        "Balanced primary ablation runs used for "
        "efficiency/failure comparisons: 28"
    )
    print(
        f"Saved: "
        f"{(TABLES_DIR / 'robustness_summary.csv').relative_to(PROJECT_ROOT)}"
    )
    print(
        f"Saved: "
        f"{(TABLES_DIR / 'efficiency_summary.csv').relative_to(PROJECT_ROOT)}"
    )
    print(
        f"Saved: "
        f"{(TABLES_DIR / 'retrieval_metrics.csv').relative_to(PROJECT_ROOT)}"
    )
    print(
        f"Saved: "
        f"{(TABLES_DIR / 'failure_taxonomy.csv').relative_to(PROJECT_ROOT)}"
    )


if __name__ == "__main__":
    main()
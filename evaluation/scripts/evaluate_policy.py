from __future__ import annotations

import argparse
import csv
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from investment_sim.schemas import (
    AnswerAssessment,
    ClaimAssessment,
    ClaimStatus,
    DecisionOption,
    NextAction,
    Recommendation,
    SimulationStage,
)
from investment_sim.simulation.case_loader import load_case
from investment_sim.simulation.question_policy import select_next_action
from investment_sim.simulation.state_engine import (
    InvalidStateTransitionError,
    begin_initial_recommendation,
    create_session,
    record_turn,
    submit_initial_recommendation,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SPEC_PATH = (
    PROJECT_ROOT
    / "evaluation"
    / "experiments"
    / "policy_cases.yaml"
)
RESULTS_DIR = (
    PROJECT_ROOT
    / "evaluation"
    / "results"
    / "policy"
)
TABLES_DIR = (
    PROJECT_ROOT
    / "evaluation"
    / "tables"
)


def load_yaml_object(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(
        path.read_text(encoding="utf-8")
    )
    if not isinstance(payload, dict):
        raise TypeError(
            f"Expected YAML object: {path}"
        )
    return payload


def git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (
        OSError,
        subprocess.CalledProcessError,
    ):
        return None


def base_recommendation() -> Recommendation:
    return Recommendation(
        decision=(
            DecisionOption
            .RECOMMEND_WITH_CONDITIONS
        ),
        thesis=(
            "The company has a credible growth "
            "thesis, subject to evidence that "
            "investment returns can offset "
            "execution and margin risks."
        ),
        supporting_claims=[
            "The company continues to report growth."
        ],
        material_risk=(
            "Investment expenditure may weaken "
            "near-term financial returns."
        ),
        unresolved_uncertainty=(
            "The timing of returns from current "
            "investment remains unclear."
        ),
        confidence=65,
    )


def initialized_state(
    case,
    *,
    stage: str,
    turn_number: int,
    issue_progress: dict[str, Any],
):
    state = create_session(
        case,
        session_id="policy-evaluation",
    )
    begin_initial_recommendation(state)
    submit_initial_recommendation(
        state,
        base_recommendation(),
    )

    state.stage = SimulationStage(stage)
    state.turn_number = turn_number

    for issue_id, raw_value in (
        issue_progress or {}
    ).items():
        if issue_id not in state.issue_progress:
            raise ValueError(
                f"Unknown issue_id in policy fixture: "
                f"{issue_id}"
            )

        progress = state.issue_progress[issue_id]

        if isinstance(raw_value, int):
            progress.coverage_score = raw_value
        elif isinstance(raw_value, dict):
            progress.coverage_score = int(
                raw_value.get(
                    "coverage_score",
                    0,
                )
            )
            progress.reasoning_score = int(
                raw_value.get(
                    "reasoning_score",
                    0,
                )
            )
        else:
            raise TypeError(
                "issue_progress values must be "
                "integers or mappings."
            )

    return state


def build_assessment(
    payload: dict[str, Any] | None,
) -> AnswerAssessment | None:
    if payload is None:
        return None

    claims = [
        ClaimAssessment(
            claim_text=str(
                item["text"]
            ),
            status=ClaimStatus(
                item["status"]
            ),
        )
        for item in payload.get(
            "claims",
            [],
        )
    ]

    return AnswerAssessment(
        question_addressed=bool(
            payload.get(
                "question_addressed",
                True,
            )
        ),
        issues_addressed=[
            str(item)
            for item in payload.get(
                "issues_addressed",
                [],
            )
        ],
        claims=claims,
        evidence_quality=int(
            payload.get(
                "evidence_quality",
                2,
            )
        ),
        reasoning_depth=int(
            payload.get(
                "reasoning_depth",
                2,
            )
        ),
        numerical_errors=[
            str(item)
            for item in payload.get(
                "numerical_errors",
                [],
            )
        ],
        acknowledges_uncertainty=bool(
            payload.get(
                "acknowledges_uncertainty",
                True,
            )
        ),
        assessor_rationale=(
            "Controlled policy-evaluation fixture."
        ),
    )


def evaluate_action_cases(
    *,
    case,
    action_cases: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    for item in action_cases:
        state = initialized_state(
            case,
            stage=str(item["stage"]),
            turn_number=int(
                item["turn_number"]
            ),
            issue_progress=dict(
                item.get(
                    "issue_coverage",
                    {},
                )
            ),
        )

        assessment = build_assessment(
            item.get("assessment")
        )

        actual_action, actual_focus = (
            select_next_action(
                case=case,
                state=state,
                latest_assessment=assessment,
            )
        )

        accepted_actions = [
            str(value)
            for value in item[
                "accepted_actions"
            ]
        ]

        expected_focus = item.get(
            "expected_focus_issue"
        )

        action_correct = (
            actual_action.value
            in accepted_actions
        )

        focus_correct = (
            expected_focus is None
            or actual_focus == expected_focus
        )

        rows.append(
            {
                "case_id": str(
                    item["id"]
                ),
                "description": str(
                    item["description"]
                ),
                "ambiguous": bool(
                    item.get(
                        "ambiguous",
                        False,
                    )
                ),
                "metric_tags": "|".join(
                    str(tag)
                    for tag in item.get(
                        "metric_tags",
                        [],
                    )
                ),
                "stage": state.stage.value,
                "turn_number": (
                    state.turn_number
                ),
                "remaining_questions": (
                    state.remaining_questions
                ),
                "accepted_actions": "|".join(
                    accepted_actions
                ),
                "actual_action": (
                    actual_action.value
                ),
                "action_correct": (
                    action_correct
                ),
                "expected_focus_issue": (
                    expected_focus
                ),
                "actual_focus_issue": (
                    actual_focus
                ),
                "focus_correct": (
                    focus_correct
                ),
                "case_pass": (
                    action_correct
                    and focus_correct
                ),
            }
        )

    return rows


def transition_assessment(
    payload: dict[str, Any],
) -> AnswerAssessment:
    enriched = {
        "question_addressed": True,
        "claims": [],
        "numerical_errors": [],
        "acknowledges_uncertainty": True,
        **payload,
    }
    result = build_assessment(enriched)
    if result is None:
        raise RuntimeError(
            "Transition assessment unexpectedly "
            "resolved to None."
        )
    return result


def evaluate_transition_cases(
    *,
    case,
    transition_cases: list[
        dict[str, Any]
    ],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    for item in transition_cases:
        state = initialized_state(
            case,
            stage=str(
                item["initial_stage"]
            ),
            turn_number=int(
                item[
                    "initial_turn_number"
                ]
            ),
            issue_progress=dict(
                item.get(
                    "initial_issue_progress",
                    {},
                )
            ),
        )

        for index, turn in enumerate(
            item.get("turns", []),
            start=1,
        ):
            assessment = (
                transition_assessment(
                    dict(
                        turn["assessment"]
                    )
                )
            )

            record_turn(
                state=state,
                question=(
                    "Controlled policy evaluation "
                    f"question {index}."
                ),
                learner_answer=(
                    "Controlled policy evaluation "
                    f"answer {index}."
                ),
                selected_action=NextAction(
                    turn["selected_action"]
                ),
                assessment=assessment,
            )

        expected = dict(
            item["expected"]
        )

        expected_stage = str(
            expected["stage"]
        )
        expected_turn = int(
            expected["turn_number"]
        )
        expected_covered = int(
            expected[
                "covered_issue_count"
            ]
        )

        actual_covered = sum(
            progress.coverage_score >= 2
            for progress
            in state.issue_progress.values()
        )

        stage_correct = (
            state.stage.value
            == expected_stage
        )
        turn_correct = (
            state.turn_number
            == expected_turn
        )
        coverage_correct = (
            actual_covered
            == expected_covered
        )

        issue_progress_correct = True
        issue_progress_notes: list[str] = []

        for issue_id, expected_values in (
            expected.get(
                "issue_progress",
                {},
            ).items()
        ):
            progress = (
                state.issue_progress[
                    issue_id
                ]
            )

            for field in (
                "coverage_score",
                "reasoning_score",
            ):
                if field not in expected_values:
                    continue

                expected_value = int(
                    expected_values[field]
                )
                actual_value = int(
                    getattr(
                        progress,
                        field,
                    )
                )

                matches = (
                    actual_value
                    == expected_value
                )
                issue_progress_correct = (
                    issue_progress_correct
                    and matches
                )

                issue_progress_notes.append(
                    f"{issue_id}.{field}="
                    f"{actual_value}"
                    f"(expected "
                    f"{expected_value})"
                )

        maximum_guard_pass: (
            bool | None
        ) = None

        if expected.get(
            "probe_maximum_guard",
            False,
        ):
            probe = state.model_copy(
                deep=True
            )

            # Isolate the hard cap itself rather
            # than relying on the final-stage guard.
            probe.stage = (
                SimulationStage
                .RISK_CHALLENGE
            )

            try:
                record_turn(
                    state=probe,
                    question=(
                        "Prohibited eighth "
                        "question."
                    ),
                    learner_answer=(
                        "Prohibited eighth "
                        "answer."
                    ),
                    selected_action=(
                        NextAction
                        .INTRODUCE_COUNTERARGUMENT
                    ),
                    assessment=(
                        transition_assessment(
                            {
                                "issues_addressed": [],
                                "evidence_quality": 2,
                                "reasoning_depth": 3,
                            }
                        )
                    ),
                )
                maximum_guard_pass = False

            except InvalidStateTransitionError:
                maximum_guard_pass = True

        case_pass = all(
            [
                stage_correct,
                turn_correct,
                coverage_correct,
                issue_progress_correct,
                (
                    maximum_guard_pass
                    is not False
                ),
            ]
        )

        rows.append(
            {
                "case_id": str(
                    item["id"]
                ),
                "description": str(
                    item["description"]
                ),
                "expected_stage": (
                    expected_stage
                ),
                "actual_stage": (
                    state.stage.value
                ),
                "stage_correct": (
                    stage_correct
                ),
                "expected_turn_number": (
                    expected_turn
                ),
                "actual_turn_number": (
                    state.turn_number
                ),
                "turn_correct": turn_correct,
                "expected_covered_issue_count": (
                    expected_covered
                ),
                "actual_covered_issue_count": (
                    actual_covered
                ),
                "coverage_correct": (
                    coverage_correct
                ),
                "issue_progress_correct": (
                    issue_progress_correct
                ),
                "issue_progress_notes": (
                    "; ".join(
                        issue_progress_notes
                    )
                ),
                "maximum_guard_pass": (
                    maximum_guard_pass
                ),
                "case_pass": case_pass,
            }
        )

    return rows


def ratio(
    numerator: int,
    denominator: int,
) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def tagged_rate(
    rows: list[dict[str, Any]],
    *,
    tag: str,
    expected_action: str,
    exclude_ambiguous: bool = True,
) -> tuple[int, int, float | None]:
    eligible = [
        row
        for row in rows
        if tag
        in str(
            row["metric_tags"]
        ).split("|")
        and (
            not exclude_ambiguous
            or not row["ambiguous"]
        )
    ]

    successes = sum(
        row["actual_action"]
        == expected_action
        for row in eligible
    )

    return (
        successes,
        len(eligible),
        ratio(
            successes,
            len(eligible),
        ),
    )


def build_summary(
    *,
    action_rows: list[
        dict[str, Any]
    ],
    transition_rows: list[
        dict[str, Any]
    ],
) -> dict[str, Any]:
    strict_rows = [
        row
        for row in action_rows
        if not row["ambiguous"]
    ]

    strict_correct = sum(
        row["case_pass"]
        for row in strict_rows
    )

    all_accepted_correct = sum(
        row["case_pass"]
        for row in action_rows
    )

    focus_rows = [
        row
        for row in strict_rows
        if row[
            "expected_focus_issue"
        ]
        is not None
    ]

    focus_correct = sum(
        row["focus_correct"]
        for row in focus_rows
    )

    transition_correct = sum(
        row["case_pass"]
        for row in transition_rows
    )

    numerical = tagged_rate(
        action_rows,
        tag="numerical_correction",
        expected_action=(
            "correct_numerical_error"
        ),
    )
    contradiction = tagged_rate(
        action_rows,
        tag="contradiction",
        expected_action=(
            "challenge_contradiction"
        ),
    )
    evidence = tagged_rate(
        action_rows,
        tag="evidence_request",
        expected_action="request_evidence",
    )
    implication = tagged_rate(
        action_rows,
        tag="implication_request",
        expected_action=(
            "request_implication"
        ),
    )
    stress = tagged_rate(
        action_rows,
        tag="stress_test_action",
        expected_action="run_stress_test",
    )
    final = tagged_rate(
        action_rows,
        tag="final_action",
        expected_action=(
            "request_final_recommendation"
        ),
    )

    maximum_guard_rows = [
        row
        for row in transition_rows
        if row[
            "maximum_guard_pass"
        ]
        is not None
    ]

    maximum_guard_successes = sum(
        row["maximum_guard_pass"]
        is True
        for row in maximum_guard_rows
    )

    return {
        "strict_action_cases": len(
            strict_rows
        ),
        "ambiguous_action_cases": (
            len(action_rows)
            - len(strict_rows)
        ),
        "strict_next_action_accuracy": (
            ratio(
                strict_correct,
                len(strict_rows),
            )
        ),
        "accepted_action_accuracy_including_ambiguous": (
            ratio(
                all_accepted_correct,
                len(action_rows),
            )
        ),
        "focus_issue_accuracy": ratio(
            focus_correct,
            len(focus_rows),
        ),
        "numerical_correction_trigger_rate": (
            numerical[2]
        ),
        "contradiction_challenge_rate": (
            contradiction[2]
        ),
        "evidence_request_rate": (
            evidence[2]
        ),
        "implication_request_rate": (
            implication[2]
        ),
        "stress_test_action_rate": (
            stress[2]
        ),
        "final_recommendation_action_rate": (
            final[2]
        ),
        "transition_cases": len(
            transition_rows
        ),
        "state_transition_pass_rate": ratio(
            transition_correct,
            len(transition_rows),
        ),
        "maximum_turn_compliance_rate": (
            ratio(
                maximum_guard_successes,
                len(maximum_guard_rows),
            )
        ),
    }


def write_csv(
    path: Path,
    rows: list[dict[str, Any]],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not rows:
        path.write_text(
            "",
            encoding="utf-8",
        )
        return

    fieldnames = list(
        rows[0].keys()
    )

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(rows)


def format_metric(
    value: Any,
) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def write_markdown_summary(
    *,
    path: Path,
    summary: dict[str, Any],
) -> None:
    lines = [
        "# Northstar controlled policy/state evaluation",
        "",
        "| Metric | Result |",
        "|---|---:|",
    ]

    for key, value in summary.items():
        label = key.replace(
            "_",
            " ",
        ).title()
        lines.append(
            f"| {label} | "
            f"{format_metric(value)} |"
        )

    lines.extend(
        [
            "",
            (
                "Strict next-action accuracy excludes "
                "fixtures explicitly marked ambiguous."
            ),
            (
                "This is a deterministic policy "
                "specification-conformance evaluation, "
                "not a human-learning outcome measure."
            ),
        ]
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run controlled Northstar "
            "state/policy evaluation."
        )
    )
    parser.add_argument(
        "--spec",
        type=Path,
        default=DEFAULT_SPEC_PATH,
    )
    args = parser.parse_args()

    spec_path = args.spec
    if not spec_path.is_absolute():
        spec_path = (
            PROJECT_ROOT
            / spec_path
        ).resolve()

    spec = load_yaml_object(
        spec_path
    )

    case_path = (
        PROJECT_ROOT
        / str(spec["case_path"])
    )
    case = load_case(case_path)

    action_cases = list(
        spec.get(
            "action_cases",
            [],
        )
    )
    transition_cases = list(
        spec.get(
            "transition_cases",
            [],
        )
    )

    action_rows = evaluate_action_cases(
        case=case,
        action_cases=action_cases,
    )

    transition_rows = (
        evaluate_transition_cases(
            case=case,
            transition_cases=(
                transition_cases
            ),
        )
    )

    summary = build_summary(
        action_rows=action_rows,
        transition_rows=(
            transition_rows
        ),
    )

    metadata = {
        "evaluation_version": (
            spec.get("version")
        ),
        "timestamp_utc": (
            datetime.now(
                UTC
            ).isoformat()
        ),
        "git_commit": git_commit(),
        "case_id": case.case_id,
        "case_path": str(
            case_path.relative_to(
                PROJECT_ROOT
            )
        ),
        "spec_path": str(
            spec_path.relative_to(
                PROJECT_ROOT
            )
        ),
        "maximum_questions": (
            case.maximum_questions
        ),
        "material_issue_ids": [
            issue.issue_id
            for issue in case.material_issues
        ],
    }

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    TABLES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    raw_path = (
        RESULTS_DIR
        / "policy_state_evaluation.json"
    )
    action_csv = (
        TABLES_DIR
        / "policy_action_cases.csv"
    )
    transition_csv = (
        TABLES_DIR
        / "policy_transition_cases.csv"
    )
    summary_csv = (
        TABLES_DIR
        / "policy_state_summary.csv"
    )
    summary_md = (
        TABLES_DIR
        / "policy_state_summary.md"
    )

    raw_path.write_text(
        json.dumps(
            {
                "metadata": metadata,
                "summary": summary,
                "action_cases": action_rows,
                "transition_cases": (
                    transition_rows
                ),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    write_csv(
        action_csv,
        action_rows,
    )
    write_csv(
        transition_csv,
        transition_rows,
    )
    write_csv(
        summary_csv,
        [summary],
    )
    write_markdown_summary(
        path=summary_md,
        summary=summary,
    )

    print(
        "Controlled policy/state evaluation"
    )
    print(
        f"Action cases: {len(action_rows)}"
    )
    print(
        "Ambiguous action cases: "
        f"{summary['ambiguous_action_cases']}"
    )
    print(
        "Strict next-action accuracy: "
        f"{format_metric(summary['strict_next_action_accuracy'])}"
    )
    print(
        "Focus issue accuracy: "
        f"{format_metric(summary['focus_issue_accuracy'])}"
    )
    print(
        "State transition pass rate: "
        f"{format_metric(summary['state_transition_pass_rate'])}"
    )
    print(
        "Maximum-turn compliance: "
        f"{format_metric(summary['maximum_turn_compliance_rate'])}"
    )
    print(
        f"Saved: {raw_path.relative_to(PROJECT_ROOT)}"
    )
    print(
        f"Saved: {summary_csv.relative_to(PROJECT_ROOT)}"
    )

    failed_unambiguous = [
        row
        for row in action_rows
        if (
            not row["ambiguous"]
            and not row["case_pass"]
        )
    ]
    failed_transitions = [
        row
        for row in transition_rows
        if not row["case_pass"]
    ]

    if (
        failed_unambiguous
        or failed_transitions
    ):
        raise SystemExit(
            "Policy/state evaluation contains "
            "unexpected conformance failures. "
            "Inspect the generated case tables."
        )


if __name__ == "__main__":
    main()
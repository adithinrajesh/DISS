from __future__ import annotations

from investment_sim.schemas import (
    AnswerAssessment,
    CaseSpec,
    ClaimStatus,
    NextAction,
    SimulationStage,
    SimulationState,
)


def highest_priority_uncovered_issue(
    case: CaseSpec,
    state: SimulationState,
) -> str | None:
    """Return the most important issue that lacks meaningful coverage."""

    uncovered = [
        issue
        for issue in case.material_issues
        if state.issue_progress[issue.issue_id].coverage_score < 2
    ]

    if not uncovered:
        return None

    uncovered.sort(key=lambda issue: issue.priority)
    return uncovered[0].issue_id


def select_next_action(
    case: CaseSpec,
    state: SimulationState,
    latest_assessment: AnswerAssessment | None,
) -> tuple[NextAction, str | None]:
    """
    Select the next simulation action.

    The returned tuple contains:
    - the action type
    - an optional issue_id
    """

    if state.stage == SimulationStage.FINAL_RECOMMENDATION:
        return NextAction.REQUEST_FINAL_RECOMMENDATION, None

    if state.stage == SimulationStage.STRESS_TEST:
        return NextAction.RUN_STRESS_TEST, None

    if state.turn_number == 0 or latest_assessment is None:
        return NextAction.ASK_OPENING_THESIS, None

    if latest_assessment.numerical_errors:
        return NextAction.CORRECT_NUMERICAL_ERROR, None

    has_contradiction = any(
        claim.status == ClaimStatus.CONTRADICTED
        for claim in latest_assessment.claims
    )

    if has_contradiction:
        return NextAction.CHALLENGE_CONTRADICTION, None

    has_unsupported_claim = any(
        claim.status == ClaimStatus.UNSUPPORTED
        for claim in latest_assessment.claims
    )

    if has_unsupported_claim or latest_assessment.evidence_quality == 0:
        return NextAction.REQUEST_EVIDENCE, None

    uncovered_issue = highest_priority_uncovered_issue(case, state)

    if uncovered_issue is not None:
        return NextAction.EXPLORE_UNCOVERED_ISSUE, uncovered_issue

    if latest_assessment.reasoning_depth < 3:
        return NextAction.REQUEST_IMPLICATION, None

    if state.remaining_questions <= 2:
        return NextAction.RUN_STRESS_TEST, None

    return NextAction.INTRODUCE_COUNTERARGUMENT, None
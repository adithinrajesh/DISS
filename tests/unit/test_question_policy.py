from pathlib import Path

from investment_sim.schemas import (
    AnswerAssessment,
    ClaimAssessment,
    ClaimStatus,
    DecisionOption,
    NextAction,
    Recommendation,
)
from investment_sim.simulation.case_loader import load_case
from investment_sim.simulation.question_policy import select_next_action
from investment_sim.simulation.state_engine import (
    begin_initial_recommendation,
    create_session,
    submit_initial_recommendation,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CASE_PATH = PROJECT_ROOT / "data" / "cases" / "microsoft_fy2025.yaml"


def build_state():
    case = load_case(CASE_PATH)
    state = create_session(case)

    begin_initial_recommendation(state)

    recommendation = Recommendation(
        decision=DecisionOption.RECOMMEND_WITH_CONDITIONS,
        thesis=(
            "The company has a credible growth thesis, subject to evidence "
            "that investment returns can offset execution and margin risks."
        ),
        supporting_claims=[
            "The company continues to report growth.",
        ],
        material_risk=(
            "Investment expenditure may weaken near-term financial returns."
        ),
        unresolved_uncertainty=(
            "The timing of returns from current investment remains unclear."
        ),
        confidence=65,
    )

    submit_initial_recommendation(state, recommendation)

    return case, state


def test_first_action_asks_for_opening_thesis() -> None:
    case, state = build_state()

    action, issue_id = select_next_action(
        case=case,
        state=state,
        latest_assessment=None,
    )

    assert action == NextAction.ASK_OPENING_THESIS
    assert issue_id is None


def test_numerical_error_has_highest_priority() -> None:
    case, state = build_state()
    state.turn_number = 1

    assessment = AnswerAssessment(
        question_addressed=True,
        issues_addressed=["margin_pressure"],
        claims=[
            ClaimAssessment(
                claim_text="Operating margin increased.",
                status=ClaimStatus.CONTRADICTED,
            )
        ],
        evidence_quality=0,
        reasoning_depth=1,
        numerical_errors=["Incorrect margin calculation."],
        acknowledges_uncertainty=False,
        assessor_rationale="The response contains several problems.",
    )

    action, issue_id = select_next_action(
        case=case,
        state=state,
        latest_assessment=assessment,
    )

    assert action == NextAction.CORRECT_NUMERICAL_ERROR
    assert issue_id is None


def test_unsupported_claim_triggers_evidence_request() -> None:
    case, state = build_state()
    state.turn_number = 1

    assessment = AnswerAssessment(
        question_addressed=True,
        issues_addressed=["growth_concentration"],
        claims=[
            ClaimAssessment(
                claim_text="Growth will definitely continue.",
                status=ClaimStatus.UNSUPPORTED,
            )
        ],
        evidence_quality=0,
        reasoning_depth=1,
        numerical_errors=[],
        acknowledges_uncertainty=False,
        assessor_rationale="The claim lacks supporting evidence.",
    )

    action, issue_id = select_next_action(
        case=case,
        state=state,
        latest_assessment=assessment,
    )

    assert action == NextAction.REQUEST_EVIDENCE
    assert issue_id is None


def test_policy_selects_highest_priority_uncovered_issue() -> None:
    case, state = build_state()
    state.turn_number = 1

    assessment = AnswerAssessment(
        question_addressed=True,
        issues_addressed=[],
        claims=[],
        evidence_quality=2,
        reasoning_depth=2,
        numerical_errors=[],
        acknowledges_uncertainty=True,
        assessor_rationale="The answer is reasonable but incomplete.",
    )

    action, issue_id = select_next_action(
        case=case,
        state=state,
        latest_assessment=assessment,
    )

    assert action == NextAction.EXPLORE_UNCOVERED_ISSUE
    assert issue_id == "capex_returns"
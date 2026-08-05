from pathlib import Path

import pytest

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
from investment_sim.simulation.state_engine import (
    InvalidStateTransitionError,
    begin_initial_recommendation,
    create_session,
    record_turn,
    submit_final_recommendation,
    submit_initial_recommendation,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CASE_PATH = PROJECT_ROOT / "data" / "cases" / "microsoft_fy2025.yaml"


def build_recommendation(
    decision: DecisionOption = DecisionOption.RECOMMEND_WITH_CONDITIONS,
) -> Recommendation:
    return Recommendation(
        decision=decision,
        thesis=(
            "The company has attractive growth prospects, but its investment "
            "requirements create material execution and margin risks."
        ),
        supporting_claims=[
            "Revenue growth remains strong.",
            "Cash generation supports continued strategic investment.",
        ],
        material_risk=(
            "Elevated capital expenditure may not produce sufficient returns."
        ),
        unresolved_uncertainty=(
            "The timing and scale of future investment returns remain uncertain."
        ),
        confidence=70,
    )


def build_assessment(
    issue_id: str = "capex_returns",
    evidence_quality: int = 2,
    reasoning_depth: int = 2,
) -> AnswerAssessment:
    return AnswerAssessment(
        question_addressed=True,
        issues_addressed=[issue_id],
        claims=[
            ClaimAssessment(
                claim_text="Capital expenditure remains a material risk.",
                status=ClaimStatus.SUPPORTED,
                evidence_ids=["evidence_001"],
                explanation="The evidence discusses elevated investment.",
            )
        ],
        evidence_quality=evidence_quality,
        reasoning_depth=reasoning_depth,
        numerical_errors=[],
        acknowledges_uncertainty=True,
        assessor_rationale="The learner addressed the question with evidence.",
    )


def test_create_session_initialises_case_issues() -> None:
    case = load_case(CASE_PATH)

    state = create_session(case, session_id="test-session")

    assert state.session_id == "test-session"
    assert state.stage == SimulationStage.BRIEFING
    assert state.turn_number == 0
    assert state.maximum_questions == 7

    assert set(state.issue_progress) == {
        "capex_returns",
        "margin_pressure",
        "growth_concentration",
    }


def test_initial_recommendation_starts_questioning() -> None:
    case = load_case(CASE_PATH)
    state = create_session(case)

    begin_initial_recommendation(state)
    submit_initial_recommendation(state, build_recommendation())

    assert state.stage == SimulationStage.THESIS_EXAMINATION
    assert state.initial_recommendation is not None
    assert state.initial_recommendation.confidence == 70


def test_final_recommendation_cannot_be_submitted_too_early() -> None:
    case = load_case(CASE_PATH)
    state = create_session(case)

    with pytest.raises(
        InvalidStateTransitionError,
        match="final recommendation",
    ):
        submit_final_recommendation(state, build_recommendation())


def test_record_turn_updates_issue_progress() -> None:
    case = load_case(CASE_PATH)
    state = create_session(case)

    begin_initial_recommendation(state)
    submit_initial_recommendation(state, build_recommendation())

    assessment = build_assessment()

    record_turn(
        state=state,
        question="How do elevated investments affect the thesis?",
        learner_answer=(
            "Capital expenditure remains a risk because returns are uncertain."
        ),
        selected_action=NextAction.EXPLORE_UNCOVERED_ISSUE,
        assessment=assessment,
    )

    progress = state.issue_progress["capex_returns"]

    assert state.turn_number == 1
    assert len(state.turn_records) == 1
    assert progress.coverage_score == 2
    assert progress.reasoning_score == 2
    assert progress.evidence_ids == ["evidence_001"]


def test_two_thesis_questions_move_to_risk_challenge() -> None:
    case = load_case(CASE_PATH)
    state = create_session(case)

    begin_initial_recommendation(state)
    submit_initial_recommendation(state, build_recommendation())

    for number in range(2):
        record_turn(
            state=state,
            question=f"Question {number + 1}",
            learner_answer="A sufficiently detailed learner response.",
            selected_action=NextAction.REQUEST_IMPLICATION,
            assessment=build_assessment(),
        )

    assert state.stage == SimulationStage.RISK_CHALLENGE
    assert state.turn_number == 2
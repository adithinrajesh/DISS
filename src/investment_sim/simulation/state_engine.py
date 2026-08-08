from __future__ import annotations

from uuid import uuid4

from investment_sim.schemas import (
    AnswerAssessment,
    CaseSpec,
    IssueProgress,
    NextAction,
    Recommendation,
    SimulationStage,
    SimulationState,
    TurnRecord,
)


class InvalidStateTransitionError(RuntimeError):
    """Raised when a simulation action is attempted at an invalid stage."""


ACTIVE_QUESTIONING_STAGES = {
    SimulationStage.THESIS_EXAMINATION,
    SimulationStage.RISK_CHALLENGE,
    SimulationStage.STRESS_TEST,
}


def _append_unique(target: list[str], values: list[str]) -> None:
    """Append values to a list without introducing duplicates."""

    for value in values:
        if value not in target:
            target.append(value)


def _change_stage(
    state: SimulationState,
    new_stage: SimulationStage,
) -> None:
    """Move the simulation to a new stage and record the transition."""

    if state.stage == new_stage:
        return

    state.stage = new_stage
    state.stage_history.append(new_stage)


def create_session(
    case: CaseSpec,
    session_id: str | None = None,
) -> SimulationState:
    """Create a fresh simulation state from a case specification."""

    resolved_session_id = session_id or str(uuid4())

    issue_progress = {
        issue.issue_id: IssueProgress()
        for issue in case.material_issues
    }

    return SimulationState(
        session_id=resolved_session_id,
        case_id=case.case_id,
        maximum_questions=case.maximum_questions,
        issue_progress=issue_progress,
    )


def begin_initial_recommendation(
    state: SimulationState,
) -> SimulationState:
    """Move from the briefing to the initial recommendation stage."""

    if state.stage != SimulationStage.BRIEFING:
        raise InvalidStateTransitionError(
            "Initial recommendation can only begin after the briefing."
        )

    _change_stage(state, SimulationStage.INITIAL_RECOMMENDATION)
    return state


def submit_initial_recommendation(
    state: SimulationState,
    recommendation: Recommendation,
) -> SimulationState:
    """Store the learner's initial recommendation and begin questioning."""

    if state.stage != SimulationStage.INITIAL_RECOMMENDATION:
        raise InvalidStateTransitionError(
            "An initial recommendation can only be submitted during "
            "the initial recommendation stage."
        )

    state.initial_recommendation = recommendation
    _change_stage(state, SimulationStage.THESIS_EXAMINATION)

    return state


def _update_issue_progress(
    state: SimulationState,
    assessment: AnswerAssessment,
) -> None:
    """Update issue-level performance from a structured assessment."""

    for issue_id in assessment.issues_addressed:
        if issue_id not in state.issue_progress:
            raise ValueError(
                f"Assessment refers to an unknown issue_id: {issue_id}"
            )

        progress = state.issue_progress[issue_id]

        progress.coverage_score = max(
            progress.coverage_score,
            min(assessment.evidence_quality, 4),
        )

        progress.reasoning_score = max(
            progress.reasoning_score,
            assessment.reasoning_depth,
        )

        _append_unique(
            progress.evidence_ids,
            assessment.cited_evidence_ids,
        )

        _append_unique(
            progress.unsupported_claims,
            assessment.unsupported_claims,
        )

        _append_unique(
            progress.contradictions,
            assessment.contradicted_claims,
        )

        _append_unique(
            progress.numerical_errors,
            assessment.numerical_errors,
        )


def _all_core_issues_covered(state: SimulationState) -> bool:
    """Return whether every case issue has meaningful coverage."""

    if not state.issue_progress:
        return False

    return all(
        progress.coverage_score >= 2
        for progress in state.issue_progress.values()
    )


def _update_stage_after_turn(
    state: SimulationState,
    completed_stage: SimulationStage,
) -> None:
    """Advance the stage according to deterministic rules."""

    if state.turn_number >= state.maximum_questions:
        _change_stage(state, SimulationStage.FINAL_RECOMMENDATION)
        return

    if completed_stage == SimulationStage.STRESS_TEST:
        _change_stage(state, SimulationStage.FINAL_RECOMMENDATION)
        return

    if (
        completed_stage == SimulationStage.THESIS_EXAMINATION
        and state.turn_number >= 2
    ):
        _change_stage(state, SimulationStage.RISK_CHALLENGE)
        return

    if (
        state.turn_number >= 3
        and completed_stage in {
            SimulationStage.THESIS_EXAMINATION,
            SimulationStage.RISK_CHALLENGE,
        }
        and (
            _all_core_issues_covered(state)
            or state.remaining_questions <= 2
        )
    ):
        _change_stage(
            state,
            SimulationStage.STRESS_TEST,
        )

def record_turn(
    state: SimulationState,
    question: str,
    learner_answer: str,
    selected_action: NextAction,
    assessment: AnswerAssessment,
) -> SimulationState:
    """Record a completed committee turn and update simulation state."""

    if state.stage not in ACTIVE_QUESTIONING_STAGES:
        raise InvalidStateTransitionError(
            "Questions and answers can only be recorded during "
            "an active questioning stage."
        )

    if state.turn_number >= state.maximum_questions:
        raise InvalidStateTransitionError(
            "The maximum number of committee questions has been reached."
        )

    completed_stage = state.stage
    next_turn_number = state.turn_number + 1

    record = TurnRecord(
        turn_number=next_turn_number,
        stage=completed_stage,
        question=question,
        learner_answer=learner_answer,
        selected_action=selected_action,
        assessment=assessment,
    )

    state.turn_number = next_turn_number
    state.questions_asked.append(question)
    state.turn_records.append(record)

    _append_unique(
        state.evidence_retrieved,
        assessment.cited_evidence_ids,
    )

    _append_unique(
        state.unsupported_claims,
        assessment.unsupported_claims,
    )

    _append_unique(
        state.contradicted_claims,
        assessment.contradicted_claims,
    )

    _append_unique(
        state.numerical_errors,
        assessment.numerical_errors,
    )

    _update_issue_progress(state, assessment)
    _update_stage_after_turn(state, completed_stage)

    return state


def submit_final_recommendation(
    state: SimulationState,
    recommendation: Recommendation,
) -> SimulationState:
    """Store the final recommendation and complete the simulation."""

    if state.stage != SimulationStage.FINAL_RECOMMENDATION:
        raise InvalidStateTransitionError(
            "A final recommendation can only be submitted during "
            "the final recommendation stage."
        )

    state.final_recommendation = recommendation
    state.simulation_complete = True

    _change_stage(state, SimulationStage.DEBRIEF)

    return state
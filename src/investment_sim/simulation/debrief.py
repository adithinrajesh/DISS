from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from investment_sim.schemas import (
    SimulationState,
)


class IssueDebrief(BaseModel):
    """Debrief information for one material issue."""

    model_config = ConfigDict(
        extra="forbid"
    )

    issue_id: str
    coverage_score: int
    reasoning_score: int

    evidence_ids: list[str]
    unsupported_claims: list[str]
    contradictions: list[str]
    numerical_errors: list[str]


class SimulationDebrief(BaseModel):
    """Deterministic summary of a completed simulation."""

    model_config = ConfigDict(
        extra="forbid"
    )

    session_id: str
    case_id: str

    questions_completed: int

    initial_decision: str
    final_decision: str
    decision_changed: bool

    initial_confidence: int
    final_confidence: int
    confidence_change: int

    issue_results: list[
        IssueDebrief
    ]

    evidence_ids: list[str]
    unsupported_claims: list[str]
    contradicted_claims: list[str]
    numerical_errors: list[str]


def _enum_value(
    value: object,
) -> str:
    """Return a stable string value for enum-like objects."""

    enum_value = getattr(
        value,
        "value",
        None,
    )

    if enum_value is not None:
        return str(
            enum_value
        )

    return str(
        value
    )


def build_simulation_debrief(
    state: SimulationState,
) -> SimulationDebrief:
    """Build a deterministic debrief from completed state."""

    if not state.simulation_complete:
        raise ValueError(
            "Cannot build a debrief before "
            "the simulation is complete."
        )

    if (
        state.initial_recommendation
        is None
        or state.final_recommendation
        is None
    ):
        raise ValueError(
            "Both recommendations are required."
        )

    initial_decision = (
        _enum_value(
            state.initial_recommendation.decision
        )
    )

    final_decision = (
        _enum_value(
            state.final_recommendation.decision
        )
    )

    issue_results = [
        IssueDebrief(
            issue_id=issue_id,
            coverage_score=(
                progress.coverage_score
            ),
            reasoning_score=(
                progress.reasoning_score
            ),
            evidence_ids=list(
                progress.evidence_ids
            ),
            unsupported_claims=list(
                progress.unsupported_claims
            ),
            contradictions=list(
                progress.contradictions
            ),
            numerical_errors=list(
                progress.numerical_errors
            ),
        )
        for issue_id, progress
        in state.issue_progress.items()
    ]

    return SimulationDebrief(
        session_id=state.session_id,
        case_id=state.case_id,
        questions_completed=(
            state.turn_number
        ),
        initial_decision=(
            initial_decision
        ),
        final_decision=(
            final_decision
        ),
        decision_changed=(
            initial_decision
            != final_decision
        ),
        initial_confidence=(
            state.initial_recommendation
            .confidence
        ),
        final_confidence=(
            state.final_recommendation
            .confidence
        ),
        confidence_change=(
            state.final_recommendation
            .confidence
            - state.initial_recommendation
            .confidence
        ),
        issue_results=(
            issue_results
        ),
        evidence_ids=list(
            state.evidence_retrieved
        ),
        unsupported_claims=list(
            state.unsupported_claims
        ),
        contradicted_claims=list(
            state.contradicted_claims
        ),
        numerical_errors=list(
            state.numerical_errors
        ),
    )
from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, model_validator


class DecisionOption(str, Enum):
    """Permitted investment recommendations."""

    RECOMMEND = "recommend_investment"
    RECOMMEND_WITH_CONDITIONS = "recommend_with_conditions"
    WATCHLIST = "watchlist_pending_evidence"
    DO_NOT_RECOMMEND = "do_not_recommend"


class SimulationStage(str, Enum):
    """Stages of the investment committee simulation."""

    BRIEFING = "briefing"
    INITIAL_RECOMMENDATION = "initial_recommendation"
    THESIS_EXAMINATION = "thesis_examination"
    RISK_CHALLENGE = "risk_challenge"
    STRESS_TEST = "stress_test"
    FINAL_RECOMMENDATION = "final_recommendation"
    DEBRIEF = "debrief"


class ScenarioContext(BaseModel):
    """Professional context and boundaries for a case."""

    purpose: str = Field(min_length=20)
    decision: str = Field(min_length=10)
    constraints: list[str] = Field(min_length=1)


class MaterialIssue(BaseModel):
    """A financial issue that the simulation should examine."""

    issue_id: str = Field(pattern=r"^[a-z0-9_]+$")
    title: str = Field(min_length=3)
    priority: int = Field(ge=1)
    concepts: list[str] = Field(min_length=1)
    expected_reasoning: list[str] = Field(min_length=1)


class CaseSpec(BaseModel):
    """Complete specification for one investment simulation case."""

    case_id: str = Field(pattern=r"^[a-z0-9_]+$")
    title: str = Field(min_length=5)

    company_name: str = Field(min_length=2)
    source_reference: str = Field(min_length=5)
    cutoff_date: str

    learner_role: str = Field(min_length=5)
    committee_role: str = Field(min_length=5)

    maximum_questions: int = Field(ge=3, le=15)

    scenario: ScenarioContext
    decision_options: list[DecisionOption] = Field(min_length=2)
    material_issues: list[MaterialIssue] = Field(min_length=1)
    common_errors: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_unique_values(self) -> CaseSpec:
        issue_ids = [issue.issue_id for issue in self.material_issues]

        if len(issue_ids) != len(set(issue_ids)):
            raise ValueError("Each material issue must have a unique issue_id.")

        priorities = [issue.priority for issue in self.material_issues]

        if len(priorities) != len(set(priorities)):
            raise ValueError("Each material issue must have a unique priority.")

        if len(self.decision_options) != len(set(self.decision_options)):
            raise ValueError("Decision options must not contain duplicates.")

        return self


class Recommendation(BaseModel):
    """An analyst's initial or final investment recommendation."""

    decision: DecisionOption
    thesis: str = Field(min_length=20)
    supporting_claims: list[str] = Field(min_length=1)
    material_risk: str = Field(min_length=10)
    unresolved_uncertainty: str = Field(min_length=10)
    confidence: int = Field(ge=0, le=100)


class IssueProgress(BaseModel):
    """Current learner performance for one material issue."""

    coverage_score: int = Field(default=0, ge=0, le=4)
    reasoning_score: int = Field(default=0, ge=0, le=4)

    evidence_ids: list[str] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    numerical_errors: list[str] = Field(default_factory=list)


class SimulationState(BaseModel):
    """Explicit state for one simulation session."""

    session_id: str
    case_id: str

    stage: SimulationStage = SimulationStage.BRIEFING
    turn_number: int = Field(default=0, ge=0)
    maximum_questions: int = Field(ge=3, le=15)

    initial_recommendation: Recommendation | None = None
    final_recommendation: Recommendation | None = None

    issue_progress: dict[str, IssueProgress] = Field(default_factory=dict)

    questions_asked: list[str] = Field(default_factory=list)
    evidence_retrieved: list[str] = Field(default_factory=list)

    simulation_complete: bool = False

    @property
    def remaining_questions(self) -> int:
        """Return the number of committee questions still available."""

        return max(self.maximum_questions - self.turn_number, 0)
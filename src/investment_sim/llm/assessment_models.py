from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ClaimAssessmentStatus = Literal[
    "supported",
    "partially_supported",
    "unsupported",
    "contradicted",
    "not_verifiable",
]


class AssessedClaim(BaseModel):
    """Evidence-grounded assessment of one learner claim."""

    model_config = ConfigDict(
        extra="forbid"
    )

    claim: str = Field(
        min_length=3,
        max_length=500,
    )

    status: ClaimAssessmentStatus

    evidence_chunk_ids: list[str] = Field(
        default_factory=list
    )

    explanation: str = Field(
        min_length=10,
        max_length=800,
    )


class NumericalConcern(BaseModel):
    """Potential numerical or financial inconsistency."""

    model_config = ConfigDict(
        extra="forbid"
    )

    learner_statement: str = Field(
        min_length=3,
        max_length=500,
    )

    concern: str = Field(
        min_length=10,
        max_length=800,
    )

    evidence_chunk_ids: list[str] = Field(
        default_factory=list
    )

    severity: Literal[
        "low",
        "medium",
        "high",
    ]


class LearnerAnswerAssessment(BaseModel):
    """Structured review of one investment-committee answer."""

    model_config = ConfigDict(
        extra="forbid"
    )

    answer_summary: str = Field(
        min_length=10,
        max_length=600,
    )

    addressed_issue_ids: list[str] = Field(
        default_factory=list
    )

    evidence_quality_score: int = Field(
        ge=0,
        le=4,
    )

    reasoning_depth_score: int = Field(
        ge=0,
        le=4,
    )

    claims: list[AssessedClaim]

    numerical_concerns: list[
        NumericalConcern
    ] = Field(
        default_factory=list
    )

    reasoning_strengths: list[str] = Field(
        default_factory=list
    )

    reasoning_gaps: list[str] = Field(
        default_factory=list
    )

    evidence_used: list[str] = Field(
        default_factory=list
    )

    requires_follow_up: bool
    question_addressed: bool

    suggested_follow_up_focus: str = Field(
        min_length=5,
        max_length=500,
    )

    assessor_confidence: float = Field(
        ge=0,
        le=1,
    )
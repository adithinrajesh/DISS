from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class GeneratedCommitteeQuestion(BaseModel):
    """One evidence-grounded portfolio-manager question."""

    model_config = ConfigDict(
        extra="forbid"
    )

    question: str = Field(
        min_length=15,
        max_length=1_500,
    )

    evidence_chunk_ids: list[str] = Field(
        default_factory=list
    )

    rationale: str = Field(
        min_length=10,
        max_length=1_500,
    )

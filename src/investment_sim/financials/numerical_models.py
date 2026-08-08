from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

SupportedMetric = Literal[
    "revenue",
    "gross_profit",
    "operating_income",
    "operating_cash_flow",
    "capital_expenditure",
    "free_cash_flow",
    "operating_margin",
    "gross_margin",
]

NumericalUnit = Literal[
    "usd",
    "usd_millions",
    "usd_billions",
    "percent",
]

VerificationStatus = Literal[
    "correct",
    "incorrect",
    "unverifiable",
]


class ExtractedNumericalClaim(BaseModel):
    """One numerical claim identified in a learner answer."""

    model_config = ConfigDict(
        extra="forbid"
    )

    claim_text: str = Field(
        min_length=3,
        max_length=500,
    )

    metric: SupportedMetric | None = None

    stated_value: float

    unit: NumericalUnit

    period_end: str | None = None


class NumericalClaimExtraction(BaseModel):
    """Structured extraction of numerical learner claims."""

    model_config = ConfigDict(
        extra="forbid"
    )

    claims: list[ExtractedNumericalClaim]


class NumericalVerificationResult(BaseModel):
    """Deterministic verification of one numerical claim."""

    model_config = ConfigDict(
        extra="forbid"
    )

    claim_text: str

    metric: SupportedMetric | None

    stated_value: float
    stated_unit: NumericalUnit

    expected_value: float | None = None
    expected_unit: NumericalUnit | None = None

    status: VerificationStatus

    absolute_error: float | None = None

    explanation: str

    source_fact_ids: list[str] = Field(
        default_factory=list
    )
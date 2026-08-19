from __future__ import annotations

from investment_sim.llm.assessment_models import (
    LearnerAnswerAssessment,
)
from investment_sim.schemas import (
    AnswerAssessment,
    ClaimAssessment,
    ClaimStatus,
)


class AssessmentAdaptationError(RuntimeError):
    """Raised when an LLM assessment cannot enter the state engine."""


LLM_TO_ENGINE_CLAIM_STATUS: dict[str, ClaimStatus] = {
    "supported": ClaimStatus.SUPPORTED,
    "partially_supported": ClaimStatus.PARTIALLY_SUPPORTED,
    "unsupported": ClaimStatus.UNSUPPORTED,
    "contradicted": ClaimStatus.CONTRADICTED,
    "not_verifiable": ClaimStatus.NOT_CHECKABLE,
    "not_checkable": ClaimStatus.NOT_CHECKABLE,
}


def _unique(
    values: list[str],
) -> list[str]:
    """Return values in original order without duplicates."""

    return list(
        dict.fromkeys(values)
    )


def _adapt_claim_status(
    status: str,
) -> ClaimStatus:
    """
    Translate the LLM-facing claim vocabulary into the
    deterministic simulation engine vocabulary.

    The LLM assessment contract uses "not_verifiable", while the
    engine's canonical ClaimStatus value is "not_checkable".
    """

    try:
        return LLM_TO_ENGINE_CLAIM_STATUS[
            status
        ]

    except KeyError as error:
        raise AssessmentAdaptationError(
            "Unknown LLM claim assessment status: "
            f"{status!r}"
        ) from error


def _build_claim_assessment(
    claim_text: str,
    status: ClaimStatus,
    evidence_ids: list[str],
    explanation: str,
) -> ClaimAssessment:
    """
    Build the project's original ClaimAssessment.

    Field discovery keeps the adapter isolated from small schema
    differences while still validating the final Pydantic object.
    """

    candidate_values: dict[
        str,
        object,
    ] = {
        "claim": claim_text,
        "claim_text": claim_text,
        "status": status,
        "evidence_ids": evidence_ids,
        "cited_evidence_ids": evidence_ids,
        "explanation": explanation,
        "rationale": explanation,
    }

    payload = {
        field_name: candidate_values[
            field_name
        ]
        for field_name
        in ClaimAssessment.model_fields
        if field_name
        in candidate_values
    }

    required_missing = [
        field_name
        for field_name, field
        in ClaimAssessment.model_fields.items()
        if (
            field.is_required()
            and field_name
            not in payload
        )
    ]

    if required_missing:
        raise AssessmentAdaptationError(
            "ClaimAssessment has unmapped "
            "required fields: "
            + ", ".join(
                required_missing
            )
        )

    return ClaimAssessment.model_validate(
        payload
    )


def adapt_llm_assessment(
    assessment: LearnerAnswerAssessment,
) -> AnswerAssessment:
    """
    Convert the richer LLM result into the existing
    deterministic engine schema.
    """

    claims = [
        _build_claim_assessment(
            claim_text=claim.claim,
            status=_adapt_claim_status(
                claim.status
            ),
            evidence_ids=(
                claim.evidence_chunk_ids
            ),
            explanation=(
                claim.explanation
            ),
        )
        for claim
        in assessment.claims
    ]

    cited_evidence_ids = _unique(
        assessment.evidence_used
        + [
            evidence_id
            for claim
            in assessment.claims
            for evidence_id
            in claim.evidence_chunk_ids
        ]
        + [
            evidence_id
            for concern
            in assessment.numerical_concerns
            for evidence_id
            in concern.evidence_chunk_ids
        ]
    )

    unsupported_claims = [
        claim.claim
        for claim
        in assessment.claims
        if claim.status
        == "unsupported"
    ]

    contradicted_claims = [
        claim.claim
        for claim
        in assessment.claims
        if claim.status
        == "contradicted"
    ]

    # LLM numerical concerns remain qualitative assessor output.
    # They must not enter the deterministic numerical-error channel.
    # Only independently verified numerical results may drive the
    # CORRECT_NUMERICAL_ERROR policy action.
    numerical_errors: list[str] = []


    candidate_values: dict[
        str,
        object,
    ] = {
        "question_addressed": (
            assessment.question_addressed
        ),
        "claims": claims,
        "issues_addressed": (
            assessment.addressed_issue_ids
        ),
        "addressed_issue_ids": (
            assessment.addressed_issue_ids
        ),
        "evidence_quality": (
            assessment.evidence_quality_score
        ),
        "reasoning_depth": (
            assessment.reasoning_depth_score
        ),
        "cited_evidence_ids": (
            cited_evidence_ids
        ),
        "evidence_ids": (
            cited_evidence_ids
        ),
        "unsupported_claims": (
            unsupported_claims
        ),
        "contradicted_claims": (
            contradicted_claims
        ),
        "numerical_errors": (
            numerical_errors
        ),
        "reasoning_strengths": (
            assessment.reasoning_strengths
        ),
        "reasoning_gaps": (
            assessment.reasoning_gaps
        ),
        "requires_follow_up": (
            assessment.requires_follow_up
        ),
        "answer_summary": (
            assessment.answer_summary
        ),
        "summary": (
            assessment.answer_summary
        ),
    }

    payload = {
        field_name: candidate_values[
            field_name
        ]
        for field_name
        in AnswerAssessment.model_fields
        if field_name
        in candidate_values
    }

    required_missing = [
        field_name
        for field_name, field
        in AnswerAssessment.model_fields.items()
        if (
            field.is_required()
            and field_name
            not in payload
        )
    ]

    if required_missing:
        raise AssessmentAdaptationError(
            "AnswerAssessment has unmapped "
            "required fields: "
            + ", ".join(
                required_missing
            )
        )

    return AnswerAssessment.model_validate(
        payload
    )
from investment_sim.llm.assessment_adapter import (
    adapt_llm_assessment,
)
from investment_sim.llm.assessment_models import (
    AssessedClaim,
    LearnerAnswerAssessment,
)


def test_adapter_maps_engine_scores() -> None:
    assessment = LearnerAnswerAssessment(
        answer_summary=(
            "The learner used one relevant fact "
            "but missed the downside."
        ),
        addressed_issue_ids=[
            "margin_pressure"
        ],
        evidence_quality_score=2,
        reasoning_depth_score=2,
        question_addressed=True,
        claims=[
            AssessedClaim(
                claim=(
                    "Infrastructure spending "
                    "immediately expands margins."
                ),
                status="contradicted",
                evidence_chunk_ids=[
                    "document.item_7.chunk_0003"
                ],
                explanation=(
                    "Evidence describes near-term "
                    "operating cost pressure."
                ),
            )
        ],
        numerical_concerns=[],
        reasoning_strengths=[
            "The learner identified margins."
        ],
        reasoning_gaps=[
            "Cost pressure was ignored."
        ],
        evidence_used=[
            "document.item_7.chunk_0003"
        ],
        requires_follow_up=True,
        suggested_follow_up_focus=(
            "Challenge the margin assumption."
        ),
        assessor_confidence=0.9,
    )

    engine_assessment = (
    adapt_llm_assessment(
        assessment
    )
    )

    assert (
    engine_assessment.question_addressed
    is True
    )

    assert (
        engine_assessment.evidence_quality
        == 2
    )

    assert (
        engine_assessment.reasoning_depth
        == 2
    )

    assert (
        engine_assessment.issues_addressed
        == ["margin_pressure"]
    )

    assert (
        engine_assessment.contradicted_claims
        == [
            (
                "Infrastructure spending "
                "immediately expands margins."
            )
        ]
    )
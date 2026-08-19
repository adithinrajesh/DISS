import pytest

from investment_sim.llm.answer_assessor import (
    AnswerAssessmentError,
    LearnerAnswerAssessor,
)
from investment_sim.llm.assessment_models import (
    AssessedClaim,
    LearnerAnswerAssessment,
)
from investment_sim.llm.fake_client import (
    FakeStructuredLLMClient,
)
from investment_sim.schemas import (
    EvidenceChunk,
    HybridSearchResult,
)

SOURCE_SHA256 = "a" * 64

CHUNK_ID = (
    "document.item_7.chunk_0003"
)


def build_evidence() -> HybridSearchResult:
    text = (
        "Cloud and AI infrastructure investments "
        "will continue to increase operating costs "
        "and may decrease operating margins."
    )

    words = text.split()

    chunk = EvidenceChunk(
        chunk_id=CHUNK_ID,
        case_id="test_case",
        document_id="document",
        section_id="document.item_7",
        item_code="7",
        section_title=(
            "Management Discussion"
        ),
        chunk_index=3,
        text=text,
        word_start=300,
        word_end=(
            300
            + len(words)
        ),
        word_count=len(words),
        source_sha256=SOURCE_SHA256,
        source_anchor="anchor_3",
    )

    return HybridSearchResult(
        rank=1,
        fusion_score=0.03,
        dense_rank=2,
        sparse_rank=1,
        dense_score=0.8,
        sparse_score=5.0,
        chunk=chunk,
    )


def build_assessment(
    evidence_id: str = "E1",
) -> LearnerAnswerAssessment:
    return LearnerAnswerAssessment(
        answer_summary=(
            "The learner expects immediate "
            "margin expansion from AI investment."
        ),
        addressed_issue_ids=[
            "margin_pressure"
        ],
        evidence_quality_score=2,
        reasoning_depth_score=2,
        claims=[
            AssessedClaim(
                claim=(
                    "AI infrastructure should "
                    "expand margins immediately."
                ),
                status="contradicted",
                evidence_chunk_ids=[
                    evidence_id
                ],
                explanation=(
                    "The supplied evidence states "
                    "that infrastructure investment "
                    "may decrease operating margins."
                ),
            )
        ],
        numerical_concerns=[],
        reasoning_strengths=[
            (
                "The learner identified margins "
                "as material."
            )
        ],
        reasoning_gaps=[
            (
                "The learner ignored the stated "
                "near-term cost pressure."
            )
        ],
        evidence_used=[
            evidence_id
        ],
        requires_follow_up=True,
        question_addressed=True,
        suggested_follow_up_focus=(
            "Ask how higher infrastructure costs "
            "change the margin thesis."
        ),
        assessor_confidence=0.95,
    )


def test_assessor_returns_grounded_output() -> None:
    fake_client = FakeStructuredLLMClient(
        outputs=[
            build_assessment()
        ]
    )

    assessor = LearnerAnswerAssessor(
        llm_client=fake_client
    )

    result = assessor.assess(
        committee_question=(
            "How could AI infrastructure "
            "spending affect margins?"
        ),
        learner_answer=(
            "AI investment should expand "
            "margins immediately."
        ),
        retrieved_evidence=[
            build_evidence()
        ],
        material_issue_ids=[
            "margin_pressure"
        ],
        simulation_stage="risk_challenge",
    )

    assert (
        result.output.claims[0].status
        == "contradicted"
    )

    assert (
        result.output.claims[0]
        .evidence_chunk_ids
        == [CHUNK_ID]
    )


def test_assessor_rejects_hallucinated_citation() -> None:
    fake_client = FakeStructuredLLMClient(
        outputs=[
            build_assessment(
                evidence_id="E999"
            ),
            build_assessment(
                evidence_id="E999"
            ),
        ]
    )

    assessor = LearnerAnswerAssessor(
        llm_client=fake_client
    )

    with pytest.raises(
        AnswerAssessmentError,
        match="unknown evidence alias",
    ):
        assessor.assess(
            committee_question=(
                "What happens to margins?"
            ),
            learner_answer=(
                "Margins immediately improve."
            ),
            retrieved_evidence=[
                build_evidence()
            ],
            material_issue_ids=[
                "margin_pressure"
            ],
            simulation_stage=(
                "risk_challenge"
            ),
        )


def test_assessor_rejects_unknown_issue() -> None:
    assessment = build_assessment()

    assessment.addressed_issue_ids = [
        "imaginary_issue"
    ]

    assessor = LearnerAnswerAssessor(
        llm_client=(
            FakeStructuredLLMClient(
                outputs=[
                    assessment,
                    assessment,
                ]
            )
        )
    )

    with pytest.raises(
        AnswerAssessmentError,
        match="unknown issue",
    ):
        assessor.assess(
            committee_question=(
                "What happens to margins?"
            ),
            learner_answer=(
                "Margins immediately improve."
            ),
            retrieved_evidence=[
                build_evidence()
            ],
            material_issue_ids=[
                "margin_pressure"
            ],
            simulation_stage=(
                "risk_challenge"
            ),
        )


def test_assessor_retries_invalid_evidence_alias() -> None:
    invalid = build_assessment(
        evidence_id=(
            "None (retrieved evidence E1 is unrelated)"
        )
    )

    valid = build_assessment(
        evidence_id="E1"
    )

    assessor = LearnerAnswerAssessor(
        llm_client=(
            FakeStructuredLLMClient(
                outputs=[
                    invalid,
                    valid,
                ]
            )
        )
    )

    result = assessor.assess(
        committee_question=(
            "What happens to margins?"
        ),
        learner_answer=(
            "Margins may face pressure."
        ),
        retrieved_evidence=[
            build_evidence()
        ],
        material_issue_ids=[
            "margin_pressure"
        ],
        simulation_stage=(
            "risk_challenge"
        ),
    )

    assert (
        result.output.evidence_used
        == [CHUNK_ID]
    )

    assert (
        result.output.claims[0]
        .evidence_chunk_ids
        == [CHUNK_ID]
    )

import pytest

from investment_sim.llm.assessment_models import (
    AssessedClaim,
    LearnerAnswerAssessment,
)
from investment_sim.llm.fake_client import (
    FakeStructuredLLMClient,
)
from investment_sim.llm.question_generator import (
    PortfolioManagerQuestionGenerator,
    QuestionGenerationError,
)
from investment_sim.llm.question_models import (
    GeneratedCommitteeQuestion,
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
        section_title="Management Discussion",
        chunk_index=3,
        text=text,
        word_start=300,
        word_end=(
            300 + len(words)
        ),
        word_count=len(words),
        source_sha256=SOURCE_SHA256,
        source_anchor="anchor_3",
    )

    return HybridSearchResult(
        rank=1,
        fusion_score=0.03,
        dense_rank=1,
        sparse_rank=1,
        dense_score=0.8,
        sparse_score=5.0,
        chunk=chunk,
    )


def build_assessment() -> LearnerAnswerAssessment:
    return LearnerAnswerAssessment(
        answer_summary=(
            "The learner expects immediate "
            "margin expansion."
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
                    "AI investment should "
                    "expand margins immediately."
                ),
                status="contradicted",
                evidence_chunk_ids=[
                    CHUNK_ID
                ],
                explanation=(
                    "Evidence states that investment "
                    "may decrease operating margins."
                ),
            )
        ],
        numerical_concerns=[],
        reasoning_strengths=[
            "The learner addressed margins."
        ],
        reasoning_gaps=[
            (
                "The learner did not account for "
                "near-term infrastructure costs."
            )
        ],
        evidence_used=[
            CHUNK_ID
        ],
        requires_follow_up=True,
        suggested_follow_up_focus=(
            "Challenge the margin assumption."
        ),
        assessor_confidence=0.95,
    )


def test_generator_returns_grounded_question() -> None:
    generated = GeneratedCommitteeQuestion(
        question=(
            "What evidence supports immediate margin "
            "expansion despite the stated increase in "
            "cloud and AI infrastructure costs?"
        ),
        evidence_chunk_ids=[
            "E1"
        ],
        rationale=(
            "The learner's margin claim conflicts with "
            "the supplied infrastructure-cost evidence."
        ),
    )

    client = FakeStructuredLLMClient(
        outputs=[
            generated,
            generated,]
    )

    generator = (
        PortfolioManagerQuestionGenerator(
            llm_client=client
        )
    )

    result = generator.generate(
        next_action=(
            "challenge_contradiction"
        ),
        focus_issue_id=(
            "margin_pressure"
        ),
        simulation_stage=(
            "risk_challenge"
        ),
        previous_question=(
            "How could AI spending affect margins?"
        ),
        learner_answer=(
            "AI spending should improve "
            "margins immediately."
        ),
        assessment=build_assessment(),
        retrieved_evidence=[
            build_evidence()
        ],
    )

    assert (
        result.output.evidence_chunk_ids
        == [CHUNK_ID]
    )

    assert (
        "margin"
        in result.output.question.lower()
    )


def test_generator_rejects_unknown_evidence() -> None:
    generated = GeneratedCommitteeQuestion(
        question=(
            "How does your margin thesis hold "
            "under higher infrastructure costs?"
        ),
        evidence_chunk_ids=[
            "E999"
        ],
        rationale=(
            "The margin assumption requires "
            "further challenge."
        ),
    )

    generator = (
        PortfolioManagerQuestionGenerator(
            llm_client=(
                FakeStructuredLLMClient(
                    outputs=[generated,
                             generated,]
                )
            )
        )
    )

    with pytest.raises(
        QuestionGenerationError,
        match="unknown evidence alias",
    ):
        generator.generate(
            next_action=(
                "challenge_contradiction"
            ),
            focus_issue_id=(
                "margin_pressure"
            ),
            simulation_stage=(
                "risk_challenge"
            ),
            previous_question=(
                "How could AI spending "
                "affect margins?"
            ),
            learner_answer=(
                "Margins should increase."
            ),
            assessment=build_assessment(),
            retrieved_evidence=[
                build_evidence()
            ],
        )


def test_generator_rejects_exact_repeat() -> None:
    previous_question = (
        "How could higher infrastructure "
        "costs affect your margin thesis?"
    )

    generated = GeneratedCommitteeQuestion(
        question=previous_question,
        evidence_chunk_ids=[
            "E1"
        ],
        rationale=(
            "The margin claim requires "
            "further challenge."
        ),
    )

    generator = (
        PortfolioManagerQuestionGenerator(
            llm_client=(
                FakeStructuredLLMClient(
                    outputs=[generated,
                             generated,]
                )
            )
        )
    )

    with pytest.raises(
        QuestionGenerationError,
        match="repeated",
    ):
        generator.generate(
            next_action=(
                "challenge_contradiction"
            ),
            focus_issue_id=(
                "margin_pressure"
            ),
            simulation_stage=(
                "risk_challenge"
            ),
            previous_question=(
                previous_question
            ),
            learner_answer=(
                "Margins should improve."
            ),
            assessment=build_assessment(),
            retrieved_evidence=[
                build_evidence()
            ],
        )

def test_generator_retries_internal_alias_leak() -> None:
    invalid = GeneratedCommitteeQuestion(
        question=(
            "According to E1, how does higher "
            "infrastructure spending affect "
            "your margin thesis?"
        ),
        evidence_chunk_ids=[
            "E1"
        ],
        rationale=(
            "The learner's margin assumption "
            "requires further challenge."
        ),
    )

    valid = GeneratedCommitteeQuestion(
        question=(
            "How does higher infrastructure "
            "spending affect your margin thesis?"
        ),
        evidence_chunk_ids=[
            "E1"
        ],
        rationale=(
            "The learner's margin assumption "
            "requires further challenge."
        ),
    )

    generator = (
        PortfolioManagerQuestionGenerator(
            llm_client=(
                FakeStructuredLLMClient(
                    outputs=[
                        invalid,
                        valid,
                    ]
                )
            )
        )
    )

    result = generator.generate(
        next_action=(
            "challenge_contradiction"
        ),
        focus_issue_id=(
            "margin_pressure"
        ),
        simulation_stage=(
            "risk_challenge"
        ),
        previous_question=(
            "How could AI spending "
            "affect margins?"
        ),
        learner_answer=(
            "Margins should increase."
        ),
        assessment=build_assessment(),
        retrieved_evidence=[
            build_evidence()
        ],
    )

    assert (
        result.output.question
        == valid.question
    )

    assert (
        result.output.evidence_chunk_ids
        == [CHUNK_ID]
    )
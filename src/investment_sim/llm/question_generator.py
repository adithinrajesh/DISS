from __future__ import annotations

from collections.abc import Sequence

from investment_sim.llm.assessment_models import (
    LearnerAnswerAssessment,
)
from investment_sim.llm.contracts import (
    StructuredLLMClient,
    StructuredLLMResult,
)
from investment_sim.llm.evidence_context import (
    build_evidence_context,
)
from investment_sim.llm.question_models import (
    GeneratedCommitteeQuestion,
)
from investment_sim.schemas import (
    HybridSearchResult,
)

QUESTION_GENERATOR_PROMPT_VERSION = (
    "pm_question_generator_v1"
)


QUESTION_GENERATOR_INSTRUCTIONS = """
You are a senior portfolio manager conducting an investment committee
simulation with a junior equity research analyst.

Python has already decided WHAT type of challenge should happen next.
Your task is only to phrase ONE concise, professional investment
committee question.

Rules:

1. Follow the supplied NEXT_ACTION exactly. Do not choose a different
   action.

2. Focus on the supplied FOCUS_ISSUE_ID.

3. Use only the supplied learner answer, structured assessment,
   simulation context, and retrieved evidence.

4. Do not introduce external financial facts or market knowledge.

5. Ask exactly one primary question.

6. The question should require reasoning, not simple fact repetition.

7. Do not tell the learner the answer.

8. When challenging a contradiction, identify the tension without
   simply correcting the learner.

9. When requesting evidence, ask what evidence supports the learner's
   claim and why it is decision-relevant.

10. When exploring an uncovered issue, connect the issue to the
    investment recommendation.

11. When stress-testing, introduce a plausible downside assumption
    supported by the supplied evidence.

12. Use only EVIDENCE_ID values present in RETRIEVED_EVIDENCE.
    Never invent evidence identifiers.

13. Evidence identifiers belong in evidence_chunk_ids. Do not put raw
    chunk identifiers into the natural-language question.

14. Keep the tone demanding but professional. This is an investment
    committee, not an exam quiz.

15. rationale is internal system metadata explaining why this question
    follows from the supplied action and assessment.

Return only the required structured output.
""".strip()


class QuestionGenerationError(RuntimeError):
    """Raised when a generated question violates constraints."""


class PortfolioManagerQuestionGenerator:
    """Generate one question from a Python-selected policy action."""

    def __init__(
        self,
        llm_client: StructuredLLMClient,
    ) -> None:
        self.llm_client = llm_client

    def generate(
        self,
        *,
        next_action: str,
        focus_issue_id: str,
        simulation_stage: str,
        previous_question: str,
        learner_answer: str,
        assessment: LearnerAnswerAssessment,
        retrieved_evidence: Sequence[
            HybridSearchResult
        ],
    ) -> StructuredLLMResult[
        GeneratedCommitteeQuestion
    ]:
        """Generate one evidence-grounded committee question."""

        cleaned_action = next_action.strip()
        cleaned_issue = focus_issue_id.strip()

        if not cleaned_action:
            raise ValueError(
                "next_action cannot be empty."
            )

        if not cleaned_issue:
            raise ValueError(
                "focus_issue_id cannot be empty."
            )

        evidence_context = build_evidence_context(
            retrieved_evidence
        )

        allowed_evidence_ids = {
            result.chunk.chunk_id
            for result in retrieved_evidence
        }

        assessment_json = (
            assessment.model_dump_json(
                indent=2
            )
        )

        user_input = f"""
SIMULATION_STAGE:
{simulation_stage}

NEXT_ACTION:
{cleaned_action}

FOCUS_ISSUE_ID:
{cleaned_issue}

PREVIOUS_COMMITTEE_QUESTION:
{previous_question}

LEARNER_ANSWER:
{learner_answer}

STRUCTURED_ASSESSMENT:
{assessment_json}

RETRIEVED_EVIDENCE:
{evidence_context}
""".strip()

        result = self.llm_client.generate(
            instructions=(
                QUESTION_GENERATOR_INSTRUCTIONS
            ),
            user_input=user_input,
            response_model=(
                GeneratedCommitteeQuestion
            ),
            prompt_version=(
                QUESTION_GENERATOR_PROMPT_VERSION
            ),
            max_output_tokens=1_200,
            metadata={
                "component": (
                    "pm_question_generator"
                ),
                "simulation_stage": (
                    simulation_stage
                ),
                "next_action": (
                    cleaned_action
                ),
                "focus_issue_id": (
                    cleaned_issue
                ),
            },
        )

        generated = result.output

        invalid_evidence_ids = (
            set(
                generated.evidence_chunk_ids
            )
            - allowed_evidence_ids
        )

        if invalid_evidence_ids:
            raise QuestionGenerationError(
                "Generated question referenced "
                "evidence that was not supplied: "
                + ", ".join(
                    sorted(
                        invalid_evidence_ids
                    )
                )
            )

        if (
            generated.question.strip()
            == previous_question.strip()
        ):
            raise QuestionGenerationError(
                "Generated question repeated the "
                "previous committee question."
            )

        return result
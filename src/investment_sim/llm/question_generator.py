from __future__ import annotations

import json
import re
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

QUESTION_GENERATION_MAX_ATTEMPTS = 2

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

11. When stress-testing, challenge a downside mechanism supported
    by the supplied evidence. Do not invent percentages, monetary
    amounts, growth rates, utilisation assumptions, or other numeric
    scenario inputs. Use a number only when it appears in the supplied
    evidence or learner answer. Until structured numerical evidence is
    available, prefer qualitative questions about direction,
    thresholds, dependencies, and conditions.

12. Evidence identifiers are short aliases such as E1, E2, and E3.
    Use only EVIDENCE_ID values supplied in RETRIEVED_EVIDENCE.
    Copy those aliases exactly. Never construct, shorten, modify, or
    invent an evidence identifier.

13. Evidence identifiers belong only in evidence_chunk_ids. Never put
    EVIDENCE_ID labels, aliases, chunk identifiers, document
    identifiers, or retrieval metadata in the natural-language
    question.

14. Keep the tone demanding but professional. This is an investment
    committee, not an exam quiz.

15. rationale is internal system metadata explaining why this question
    follows from the supplied action and assessment.

16. Write the question entirely in English.

Return only the required structured output.
""".strip()


class QuestionGenerationError(RuntimeError):
    """Raised when a generated question violates constraints."""


def _build_assessment_prompt_payload(
    assessment: LearnerAnswerAssessment,
) -> dict[str, object]:
    """
    Build a model-facing assessment without provenance identifiers.

    The question generator receives reasoning from the previous
    assessment, but it must cite only the evidence retrieved
    specifically for the next question.
    """

    known_evidence_ids = set(
        assessment.evidence_used
    )

    for claim in assessment.claims:
        known_evidence_ids.update(
            claim.evidence_chunk_ids
        )

    for concern in assessment.numerical_concerns:
        known_evidence_ids.update(
            concern.evidence_chunk_ids
        )

    def clean_text(
        text: str,
    ) -> str:
        """
        Remove previous-turn evidence identifiers from free text.

        The assessor may mention either real chunk IDs or aliases such
        as E1 in explanatory text. Neither should be copied into the
        next generated committee question.
        """

        cleaned = text

        for evidence_id in sorted(
            known_evidence_ids,
            key=len,
            reverse=True,
        ):
            cleaned = cleaned.replace(
                evidence_id,
                "the cited evidence",
            )

        cleaned = re.sub(
            r"\bE\d+\b",
            "the cited evidence",
            cleaned,
        )

        return cleaned

    return {
        "answer_summary": clean_text(
            assessment.answer_summary
        ),
        "question_addressed": (
            assessment.question_addressed
        ),
        "addressed_issue_ids": (
            assessment.addressed_issue_ids
        ),
        "evidence_quality_score": (
            assessment.evidence_quality_score
        ),
        "reasoning_depth_score": (
            assessment.reasoning_depth_score
        ),
        "claims": [
            {
                "claim": clean_text(
                    claim.claim
                ),
                "status": claim.status,
                "explanation": clean_text(
                    claim.explanation
                ),
            }
            for claim in assessment.claims
        ],
        "numerical_concerns": [
            {
                "learner_statement": clean_text(
                    concern.learner_statement
                ),
                "concern": clean_text(
                    concern.concern
                ),
                "severity": concern.severity,
            }
            for concern
            in assessment.numerical_concerns
        ],
        "reasoning_strengths": [
            clean_text(value)
            for value
            in assessment.reasoning_strengths
        ],
        "reasoning_gaps": [
            clean_text(value)
            for value
            in assessment.reasoning_gaps
        ],
        "requires_follow_up": (
            assessment.requires_follow_up
        ),
        "suggested_follow_up_focus": clean_text(
            assessment.suggested_follow_up_focus
        ),
        "assessor_confidence": (
            assessment.assessor_confidence
        ),
    }


class PortfolioManagerQuestionGenerator:
    """
    Generate one PM question from a Python-selected policy action.

    The deterministic policy decides what the system should do next.
    The language model only phrases that decision naturally.
    """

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
        cleaned_stage = simulation_stage.strip()
        cleaned_previous_question = (
            previous_question.strip()
        )
        cleaned_learner_answer = (
            learner_answer.strip()
        )

        if not cleaned_action:
            raise ValueError(
                "next_action cannot be empty."
            )

        if not cleaned_issue:
            raise ValueError(
                "focus_issue_id cannot be empty."
            )

        if not cleaned_stage:
            raise ValueError(
                "simulation_stage cannot be empty."
            )

        if not cleaned_previous_question:
            raise ValueError(
                "previous_question cannot be empty."
            )

        if not cleaned_learner_answer:
            raise ValueError(
                "learner_answer cannot be empty."
            )

        # Give the language model short aliases rather than long
        # provenance IDs. Python restores the real IDs afterwards.
        alias_to_chunk_id = {
            f"E{index}": result.chunk.chunk_id
            for index, result in enumerate(
                retrieved_evidence,
                start=1,
            )
        }

        chunk_id_to_alias = {
            chunk_id: alias
            for alias, chunk_id
            in alias_to_chunk_id.items()
        }

        evidence_context = (
            build_evidence_context(
                retrieved_evidence,
                evidence_id_aliases=(
                    chunk_id_to_alias
                ),
            )
        )

        # Do not expose previous-turn chunk IDs to the question
        # generator. It should cite only the newly retrieved evidence.
        assessment_payload = (
            _build_assessment_prompt_payload(
                assessment
            )
        )

        assessment_json = json.dumps(
            assessment_payload,
            indent=2,
            ensure_ascii=False,
        )

        user_input = f"""
SIMULATION_STAGE:
{cleaned_stage}

NEXT_ACTION:
{cleaned_action}

FOCUS_ISSUE_ID:
{cleaned_issue}

PREVIOUS_COMMITTEE_QUESTION:
{cleaned_previous_question}

LEARNER_ANSWER:
{cleaned_learner_answer}

STRUCTURED_ASSESSMENT:
{assessment_json}

RETRIEVED_EVIDENCE:
{evidence_context}
""".strip()

        retry_requirement = ""

        for attempt in range(
            1,
            QUESTION_GENERATION_MAX_ATTEMPTS + 1,
        ):
            attempt_user_input = user_input

            if retry_requirement:
                attempt_user_input = (
                    f"{user_input}\n\n"
                    "REGENERATION_REQUIREMENT:\n"
                    f"{retry_requirement}\n"
                    "Generate the question again. "
                    "Do not repeat the invalid output. "
                    "Evidence aliases such as E1 belong only "
                    "in evidence_chunk_ids, never in the "
                    "natural-language question."
                )

            result = self.llm_client.generate(
                instructions=(
                    QUESTION_GENERATOR_INSTRUCTIONS
                ),
                user_input=(
                    attempt_user_input
                ),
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
                        cleaned_stage
                    ),
                    "next_action": (
                        cleaned_action
                    ),
                    "focus_issue_id": (
                        cleaned_issue
                    ),
                    "generation_attempt": str(
                        attempt
                    ),
                },
            )

            generated = result.output

            validation_error: (
                str | None
            ) = None

            invalid_aliases = (
                set(
                    generated.evidence_chunk_ids
                )
                - set(
                    alias_to_chunk_id
                )
            )

            if invalid_aliases:
                validation_error = (
                    "Generated question referenced "
                    "an unknown evidence alias: "
                    + ", ".join(
                        sorted(
                            invalid_aliases
                        )
                    )
                )

            elif (
                generated.question
                .strip()
                .casefold()
                == cleaned_previous_question
                .casefold()
            ):
                validation_error = (
                    "Generated question repeated "
                    "the previous committee question."
                )

            else:
                for alias, chunk_id in (
                    alias_to_chunk_id.items()
                ):
                    if (
                        chunk_id
                        in generated.question
                    ):
                        validation_error = (
                            "Generated question exposed "
                            "an internal chunk identifier."
                        )
                        break

                    if re.search(
                        rf"\b{re.escape(alias)}\b",
                        generated.question,
                    ):
                        validation_error = (
                            "Generated question exposed "
                            "an internal evidence alias."
                        )
                        break

            if validation_error is not None:
                if (
                    attempt
                    >= QUESTION_GENERATION_MAX_ATTEMPTS
                ):
                    raise QuestionGenerationError(
                        validation_error
                    )

                retry_requirement = (
                    validation_error
                )

                continue

            resolved_ids = [
                alias_to_chunk_id[
                    evidence_alias
                ]
                for evidence_alias
                in generated.evidence_chunk_ids
            ]

            resolved_output = (
                generated.model_copy(
                    update={
                        "evidence_chunk_ids": (
                            resolved_ids
                        )
                    }
                )
            )

            return StructuredLLMResult(
                output=resolved_output,
                provider=result.provider,
                requested_model=(
                    result.requested_model
                ),
                resolved_model=(
                    result.resolved_model
                ),
                request_id=result.request_id,
                response_id=result.response_id,
                latency_seconds=(
                    result.latency_seconds
                ),
                usage=result.usage,
                prompt_version=(
                    result.prompt_version
                ),
            )

        raise QuestionGenerationError(
            "Question generation failed "
            "without a valid output."
        )
from __future__ import annotations

from dataclasses import dataclass

from investment_sim.financials.numerical_adapter import (
    add_deterministic_numerical_results,
)
from investment_sim.financials.numerical_models import (
    NumericalVerificationResult,
)
from investment_sim.financials.numerical_service import (
    NumericalVerificationService,
)
from investment_sim.llm.answer_assessor import (
    LearnerAnswerAssessor,
)
from investment_sim.llm.assessment_adapter import (
    adapt_llm_assessment,
)
from investment_sim.llm.assessment_models import (
    LearnerAnswerAssessment,
)
from investment_sim.llm.question_generator import (
    PortfolioManagerQuestionGenerator,
)
from investment_sim.retrieval.hybrid_service import (
    HybridEvidenceRetriever,
)
from investment_sim.schemas import (
    AnswerAssessment,
    CaseSpec,
    HybridSearchResult,
    NextAction,
    SimulationStage,
    SimulationState,
)
from investment_sim.simulation.question_policy import (
    highest_priority_uncovered_issue,
    select_next_action,
)
from investment_sim.simulation.state_engine import (
    ACTIVE_QUESTIONING_STAGES,
    record_turn,
)

OPENING_THESIS_QUESTION = (
    "Defend your initial recommendation. What are the "
    "two or three most important pieces of evidence "
    "supporting your thesis, and what is the main risk "
    "that could prove you wrong?"
)


FINAL_RECOMMENDATION_QUESTION = (
    "State your final investment recommendation and "
    "explain what changed, if anything, from your "
    "initial view. Identify the most important evidence "
    "and the principal remaining risk."
)


@dataclass(frozen=True)
class CommitteePrompt:
    """One system-controlled committee prompt."""

    question: str
    action: NextAction
    focus_issue_id: str | None
    evidence: tuple[
        HybridSearchResult,
        ...,
    ] = ()


@dataclass(frozen=True)
class TurnOutcome:
    """Complete result of processing one learner answer."""

    state: SimulationState

    llm_assessment: LearnerAnswerAssessment
    engine_assessment: AnswerAssessment

    assessment_evidence: tuple[
        HybridSearchResult,
        ...,
    ]

    numerical_results: tuple[
        NumericalVerificationResult,
        ...,
    ]

    next_prompt: CommitteePrompt


class SimulationOrchestrationError(RuntimeError):
    """Raised when end-to-end simulation orchestration fails."""


class InvestmentCommitteeOrchestrator:
    """
    Connect deterministic simulation control to retrieval,
    structured LLM assessment, numerical verification,
    and question generation.
    """

    def __init__(
        self,
        *,
        case: CaseSpec,
        retriever: HybridEvidenceRetriever,
        assessor: LearnerAnswerAssessor,
        question_generator: (
            PortfolioManagerQuestionGenerator
        ),
        numerical_service: (
            NumericalVerificationService | None
        ) = None,
    ) -> None:
        self.case = case
        self.retriever = retriever
        self.assessor = assessor
        self.question_generator = (
            question_generator
        )
        self.numerical_service = (
            numerical_service
        )

    def opening_prompt(
        self,
        state: SimulationState,
    ) -> CommitteePrompt:
        """Return the deterministic first committee question."""

        if (
            state.stage
            != SimulationStage.THESIS_EXAMINATION
        ):
            raise SimulationOrchestrationError(
                "Opening thesis question requires "
                "THESIS_EXAMINATION stage."
            )

        action, issue_id = select_next_action(
            case=self.case,
            state=state,
            latest_assessment=None,
        )

        if (
            action
            != NextAction.ASK_OPENING_THESIS
        ):
            raise SimulationOrchestrationError(
                "Question policy did not select "
                "ASK_OPENING_THESIS."
            )

        return CommitteePrompt(
            question=OPENING_THESIS_QUESTION,
            action=action,
            focus_issue_id=issue_id,
        )

    def _assessment_query(
        self,
        *,
        question: str,
        learner_answer: str,
    ) -> str:
        """Build a retrieval query for evaluating an answer."""

        return (
            f"Committee question: {question}\n"
            f"Learner answer: {learner_answer}"
        )

    def _resolve_focus_issue(
        self,
        *,
        state: SimulationState,
        assessment: AnswerAssessment,
        policy_issue_id: str | None,
    ) -> str:
        """
        Deterministically choose the issue used to ground
        the next generated question.
        """

        if policy_issue_id is not None:
            return policy_issue_id

        issues_by_priority = sorted(
            self.case.material_issues,
            key=lambda issue: issue.priority,
        )

        addressed = set(
            assessment.issues_addressed
        )

        for issue in issues_by_priority:
            if issue.issue_id in addressed:
                return issue.issue_id

        uncovered = (
            highest_priority_uncovered_issue(
                self.case,
                state,
            )
        )

        if uncovered is not None:
            return uncovered

        if not issues_by_priority:
            raise SimulationOrchestrationError(
                "The case defines no material issues."
            )

        weakest_issue = min(
            issues_by_priority,
            key=lambda issue: (
                state.issue_progress[
                    issue.issue_id
                ].coverage_score,
                issue.priority,
            ),
        )

        return weakest_issue.issue_id

    def _next_question_query(
        self,
        *,
        action: NextAction,
        focus_issue_id: str,
        previous_question: str,
        learner_answer: str,
    ) -> str:
        """Build a retrieval query for the next challenge."""

        readable_issue = (
            focus_issue_id.replace(
                "_",
                " ",
            )
        )

        readable_action = (
            action.value.replace(
                "_",
                " ",
            )
        )

        return (
            f"Investment issue: {readable_issue}. "
            f"Required challenge: {readable_action}. "
            f"Previous committee question: "
            f"{previous_question} "
            f"Learner answer: {learner_answer}"
        )

    def process_answer(
        self,
        *,
        state: SimulationState,
        current_prompt: CommitteePrompt,
        learner_answer: str,
    ) -> TurnOutcome:
        """Process one complete learner response."""

        if (
            state.stage
            not in ACTIVE_QUESTIONING_STAGES
        ):
            raise SimulationOrchestrationError(
                "Learner answers can only be processed "
                "during active questioning."
            )

        cleaned_answer = (
            learner_answer.strip()
        )

        if not cleaned_answer:
            raise ValueError(
                "Learner answer cannot be empty."
            )

        stage_before_turn = (
            state.stage
        )

        # ---------------------------------------------------------
        # 1. Retrieve evidence for assessing the learner answer.
        # ---------------------------------------------------------

        assessment_evidence = (
            self.retriever.search(
                self._assessment_query(
                    question=(
                        current_prompt.question
                    ),
                    learner_answer=(
                        cleaned_answer
                    ),
                )
            )
        )

        # ---------------------------------------------------------
        # 2. Ask the LLM for a structured qualitative assessment.
        # ---------------------------------------------------------

        llm_result = (
            self.assessor.assess(
                committee_question=(
                    current_prompt.question
                ),
                learner_answer=(
                    cleaned_answer
                ),
                retrieved_evidence=(
                    assessment_evidence
                ),
                material_issue_ids=[
                    issue.issue_id
                    for issue
                    in self.case.material_issues
                ],
                simulation_stage=(
                    stage_before_turn.value
                ),
            )
        )

        # ---------------------------------------------------------
        # 3. Convert the richer LLM assessment into the smaller,
        #    deterministic state-engine contract.
        # ---------------------------------------------------------

        engine_assessment = (
            adapt_llm_assessment(
                llm_result.output
            )
        )

        # ---------------------------------------------------------
        # 4. Run deterministic numerical verification.
        #
        #    If the answer has no numerical claims, the numerical
        #    service can return an empty tuple without an extra LLM
        #    extraction call.
        # ---------------------------------------------------------

        numerical_results: tuple[
            NumericalVerificationResult,
            ...,
        ] = ()

        if (
            self.numerical_service
            is not None
        ):
            numerical_verification = (
                self.numerical_service
                .verify_answer(
                    cleaned_answer
                )
            )

            numerical_results = (
                numerical_verification.results
            )

            engine_assessment = (
                add_deterministic_numerical_results(
                    assessment=(
                        engine_assessment
                    ),
                    results=(
                        numerical_results
                    ),
                )
            )

        # ---------------------------------------------------------
        # 5. Record the completed turn.
        #
        #    IMPORTANT:
        #    selected_action is the action that GENERATED the
        #    question just answered. It is not the next action.
        # ---------------------------------------------------------

        record_turn(
            state=state,
            question=(
                current_prompt.question
            ),
            learner_answer=(
                cleaned_answer
            ),
            selected_action=(
                current_prompt.action
            ),
            assessment=(
                engine_assessment
            ),
        )

        # ---------------------------------------------------------
        # 6. Python policy selects what happens next.
        # ---------------------------------------------------------

        (
            next_action,
            policy_issue_id,
        ) = select_next_action(
            case=self.case,
            state=state,
            latest_assessment=(
                engine_assessment
            ),
        )

        # ---------------------------------------------------------
        # 7. Final recommendation is deterministic and does not
        #    require another LLM-generated committee question.
        # ---------------------------------------------------------

        if (
            next_action
            == NextAction.REQUEST_FINAL_RECOMMENDATION
        ):
            next_prompt = CommitteePrompt(
                question=(
                    FINAL_RECOMMENDATION_QUESTION
                ),
                action=(
                    next_action
                ),
                focus_issue_id=None,
            )

            return TurnOutcome(
                state=state,
                llm_assessment=(
                    llm_result.output
                ),
                engine_assessment=(
                    engine_assessment
                ),
                assessment_evidence=tuple(
                    assessment_evidence
                ),
                numerical_results=(
                    numerical_results
                ),
                next_prompt=(
                    next_prompt
                ),
            )

        # ---------------------------------------------------------
        # 8. Resolve which material issue should ground the next
        #    committee challenge.
        # ---------------------------------------------------------

        focus_issue_id = (
            self._resolve_focus_issue(
                state=state,
                assessment=(
                    engine_assessment
                ),
                policy_issue_id=(
                    policy_issue_id
                ),
            )
        )

        # ---------------------------------------------------------
        # 9. Retrieve evidence specifically for the next challenge.
        # ---------------------------------------------------------

        next_question_evidence = (
            self.retriever.search(
                self._next_question_query(
                    action=(
                        next_action
                    ),
                    focus_issue_id=(
                        focus_issue_id
                    ),
                    previous_question=(
                        current_prompt.question
                    ),
                    learner_answer=(
                        cleaned_answer
                    ),
                )
            )
        )

        # ---------------------------------------------------------
        # 10. LLM phrases the Python-selected next action.
        #
        #     Note:
        #     The deterministic numerical result already affects
        #     engine_assessment and therefore the policy. A later
        #     small extension will also pass the numerical result
        #     directly into the question-generator prompt so the
        #     generated wording can cite the exact correction.
        # ---------------------------------------------------------

        generated_result = (
            self.question_generator.generate(
                next_action=(
                    next_action.value
                ),
                focus_issue_id=(
                    focus_issue_id
                ),
                simulation_stage=(
                    state.stage.value
                ),
                previous_question=(
                    current_prompt.question
                ),
                learner_answer=(
                    cleaned_answer
                ),
                assessment=(
                    llm_result.output
                ),
                retrieved_evidence=(
                    next_question_evidence
                ),
            )
        )

        next_prompt = CommitteePrompt(
            question=(
                generated_result.output.question
            ),
            action=(
                next_action
            ),
            focus_issue_id=(
                focus_issue_id
            ),
            evidence=tuple(
                next_question_evidence
            ),
        )

        # ---------------------------------------------------------
        # 11. Return the complete turn record.
        # ---------------------------------------------------------

        return TurnOutcome(
            state=state,
            llm_assessment=(
                llm_result.output
            ),
            engine_assessment=(
                engine_assessment
            ),
            assessment_evidence=tuple(
                assessment_evidence
            ),
            numerical_results=(
                numerical_results
            ),
            next_prompt=(
                next_prompt
            ),
        )
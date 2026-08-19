from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field

from investment_sim.config import Settings
from investment_sim.data.filing_downloader import calculate_sha256
from investment_sim.financials.numerical_service import (
    NumericalVerificationService,
)
from investment_sim.financials.xbrl_facts import FinancialFactSet
from investment_sim.llm.answer_assessor import LearnerAnswerAssessor
from investment_sim.llm.assessment_models import LearnerAnswerAssessment
from investment_sim.llm.evidence_context import build_evidence_context
from investment_sim.llm.numerical_claim_extractor import (
    NumericalClaimExtractor,
)
from investment_sim.llm.openai_client import OpenAIStructuredClient
from investment_sim.llm.question_generator import (
    PortfolioManagerQuestionGenerator,
)
from investment_sim.retrieval.bm25_index import BM25Index
from investment_sim.retrieval.dense_index import DenseIndex
from investment_sim.retrieval.embedding_model import (
    SentenceTransformerEmbedder,
)
from investment_sim.retrieval.hybrid_service import (
    HybridEvidenceRetriever,
)
from investment_sim.schemas import (
    CaseSpec,
    ChunkCollection,
    DenseIndexManifest,
    HybridSearchResult,
    NextAction,
    Recommendation,
)
from investment_sim.simulation.case_loader import load_case
from investment_sim.simulation.orchestrator import (
    FINAL_RECOMMENDATION_QUESTION,
    OPENING_THESIS_QUESTION,
    InvestmentCommitteeOrchestrator,
)
from investment_sim.simulation.state_engine import (
    begin_initial_recommendation,
    create_session,
    submit_final_recommendation,
    submit_initial_recommendation,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CONFIG_PATH = (
    PROJECT_ROOT
    / "evaluation"
    / "configs"
    / "ablation.yaml"
)

PROFILES_PATH = (
    PROJECT_ROOT
    / "evaluation"
    / "experiments"
    / "analyst_profiles.yaml"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "evaluation"
    / "results"
    / "ablation"
)

CASE_ID = "northstar_technology_fy2025"

DOCUMENT_ID = (
    "northstar_technology_fy2025."
    "10k.0000950170-25-100235"
)


class StatelessDecision(BaseModel):
    """LLM-selected action for A/B only."""

    model_config = ConfigDict(
        extra="forbid"
    )

    next_action: NextAction

    focus_issue_id: str | None = None

    question: str = Field(
        min_length=15,
        max_length=700,
    )

    evidence_ids: list[str] = Field(
        default_factory=list
    )

    rationale: str = Field(
        min_length=10,
        max_length=700,
    )


UNGROUNDED_ASSESSOR_INSTRUCTIONS = """
You are evaluating a junior analyst in an investment committee
simulation.

This is the LLM-only ablation condition.

No retrieved evidence is available.

Use only:
- the committee question
- the learner answer
- the initial recommendation
- the supplied material issue labels

Do not use external knowledge.

Return the LearnerAnswerAssessment schema.

Because no retrieved evidence is available:
- evidence_chunk_ids must always be empty
- evidence_used must always be empty
- do not call a factual claim supported from model memory
- use not_verifiable when the supplied context cannot verify it

Numerical concerns are LLM concerns only.
They are not deterministic numerical verification.

Evaluate whether the question was addressed and the depth of reasoning.
Do not reward verbosity.
""".strip()


STATELESS_DECISION_INSTRUCTIONS = """
You are the senior portfolio manager in an investment committee
simulation.

This is a stateless ablation baseline.

Choose and phrase the next committee challenge using only:
- the current turn
- the initial recommendation
- the material issue labels
- any evidence supplied in this prompt

There is:
- no persistent issue-progress state
- no deterministic next-action policy
- no deterministic numerical verification

Choose exactly one next_action from the supplied schema.

Do not choose ask_opening_thesis after turn 1.

Use request_final_recommendation only when the interaction is
sufficient to end questioning.

If retrieved evidence is supplied, use only that evidence for factual
grounding.

If no evidence is supplied, do not introduce external facts.

evidence_ids may contain only aliases such as E1 or E2 that appear in
RETRIEVED_EVIDENCE.

Do not put evidence aliases in the natural-language question.

Numerical concerns are LLM-generated concerns only.

Ask one concise question requiring investment reasoning.
""".strip()

STATELESS_GENERATION_MAX_ATTEMPTS = 2


def load_yaml(
    path: Path,
) -> dict:
    payload = yaml.safe_load(
        path.read_text(
            encoding="utf-8"
        )
    )

    if not isinstance(
        payload,
        dict,
    ):
        raise TypeError(
            f"Expected YAML object: {path}"
        )

    return payload


def load_json_object(
    path: Path,
) -> dict:
    payload = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    if not isinstance(
        payload,
        dict,
    ):
        raise TypeError(
            f"Expected JSON object: {path}"
        )

    return payload


def sha256_file(
    path: Path,
) -> str:
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def git_commit() -> str | None:
    try:
        return subprocess.check_output(
            [
                "git",
                "rev-parse",
                "HEAD",
            ],
            cwd=PROJECT_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()

    except (
        OSError,
        subprocess.CalledProcessError,
    ):
        return None


def build_retriever(
    settings: Settings,
) -> HybridEvidenceRetriever:
    manifest_path = (
        settings.project_root
        / "data"
        / "manifests"
        / CASE_ID
        / (
            f"{DOCUMENT_ID}"
            ".dense_index.json"
        )
    )

    manifest = (
        DenseIndexManifest.model_validate(
            load_json_object(
                manifest_path
            )
        )
    )

    chunks_path = (
        settings.project_root
        / manifest.chunks_path
    )

    embeddings_path = (
        settings.project_root
        / manifest.embeddings_path
    )

    if (
        calculate_sha256(
            embeddings_path
        )
        != manifest.embeddings_sha256
    ):
        raise RuntimeError(
            "Embedding checksum mismatch."
        )

    collection = (
        ChunkCollection.model_validate(
            load_json_object(
                chunks_path
            )
        )
    )

    embeddings = np.load(
        embeddings_path,
        allow_pickle=False,
    )

    return HybridEvidenceRetriever(
        dense_index=DenseIndex(
            chunks=collection.chunks,
            embeddings=embeddings,
        ),
        sparse_index=BM25Index(
            chunks=collection.chunks,
        ),
        embedder=(
            SentenceTransformerEmbedder(
                model_name=manifest.model_name,
            )
        ),
        candidate_k=20,
        top_k=5,
    )


def load_fact_set(
    settings: Settings,
) -> FinancialFactSet:
    path = (
        settings.project_root
        / "data"
        / "processed"
        / "financial_facts"
        / "northstar_fy2025.json"
    )

    return (
        FinancialFactSet
        .model_validate_json(
            path.read_text(
                encoding="utf-8"
            )
        )
    )


def evidence_ids(
    results,
) -> list[str]:
    return [
        result.chunk.chunk_id
        for result in results
    ]


def log_line_count(
    path: Path,
) -> int:
    if not path.exists():
        return 0

    with path.open(
        "r",
        encoding="utf-8",
    ) as handle:
        return sum(
            1
            for _ in handle
        )


def read_new_logs(
    path: Path,
    start_line: int,
) -> list[dict]:
    if not path.exists():
        return []

    records: list[dict] = []

    with path.open(
        "r",
        encoding="utf-8",
    ) as handle:
        for index, line in enumerate(
            handle
        ):
            if index < start_line:
                continue

            line = line.strip()

            if line:
                records.append(
                    json.loads(
                        line
                    )
                )

    return records


def efficiency_summary(
    records: list[dict],
    wall_seconds: float,
) -> dict:
    successful = [
        record
        for record in records
        if record.get(
            "success"
        )
        is True
    ]

    return {
        "wall_seconds": (
            wall_seconds
        ),
        "llm_calls": (
            len(records)
        ),
        "successful_llm_calls": (
            len(successful)
        ),
        "llm_latency_seconds": sum(
            float(
                record.get(
                    "latency_seconds",
                    0.0,
                )
            )
            for record in records
        ),
        "input_tokens": sum(
            int(
                record.get(
                    "input_tokens",
                    0,
                )
            )
            for record in successful
        ),
        "output_tokens": sum(
            int(
                record.get(
                    "output_tokens",
                    0,
                )
            )
            for record in successful
        ),
        "total_tokens": sum(
            int(
                record.get(
                    "total_tokens",
                    0,
                )
            )
            for record in successful
        ),
        "components": [
            record.get(
                "metadata",
                {},
            ).get(
                "component"
            )
            for record in records
        ],
        "calls": records,
    }


def grounding_counts(
    assessment: LearnerAnswerAssessment,
) -> dict:
    statuses = [
        claim.status
        for claim
        in assessment.claims
    ]

    return {
        "supported_claims": (
            statuses.count(
                "supported"
            )
        ),
        "partially_supported_claims": (
            statuses.count(
                "partially_supported"
            )
        ),
        "unsupported_claims": (
            statuses.count(
                "unsupported"
            )
        ),
        "contradicted_claims": (
            statuses.count(
                "contradicted"
            )
        ),
        "not_verifiable_claims": (
            statuses.count(
                "not_verifiable"
            )
        ),
        "evidence_attribution_count": (
            len(
                assessment.evidence_used
            )
        ),
    }


def clean_assessment_for_prompt(
    assessment: LearnerAnswerAssessment,
) -> dict:
    return {
        "answer_summary": (
            assessment.answer_summary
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
                "claim": claim.claim,
                "status": claim.status,
                "explanation": (
                    claim.explanation
                ),
            }
            for claim
            in assessment.claims
        ],
        "numerical_concerns": [
            {
                "learner_statement": (
                    concern
                    .learner_statement
                ),
                "concern": (
                    concern.concern
                ),
                "severity": (
                    concern.severity
                ),
            }
            for concern
            in assessment.numerical_concerns
        ],
        "reasoning_strengths": (
            assessment.reasoning_strengths
        ),
        "reasoning_gaps": (
            assessment.reasoning_gaps
        ),
        "requires_follow_up": (
            assessment.requires_follow_up
        ),
        "question_addressed": (
            assessment.question_addressed
        ),
        "suggested_follow_up_focus": (
            assessment
            .suggested_follow_up_focus
        ),
    }


def assess_llm_only(
    *,
    llm_client: OpenAIStructuredClient,
    case: CaseSpec,
    initial_recommendation: Recommendation,
    question: str,
    learner_answer: str,
) -> LearnerAnswerAssessment:
    base_user_input = json.dumps(
        {
            "material_issue_ids": [
                issue.issue_id
                for issue in case.material_issues
            ],
            "initial_recommendation": (
                initial_recommendation.model_dump(
                    mode="json"
                )
            ),
            "committee_question": question,
            "learner_answer": learner_answer,
        },
        indent=2,
    )

    retry_requirement = ""

    for attempt in range(
        1,
        STATELESS_GENERATION_MAX_ATTEMPTS + 1,
    ):
        attempt_user_input = base_user_input

        if retry_requirement:
            attempt_user_input = (
                f"{base_user_input}\n\n"
                "REGENERATION_REQUIREMENT:\n"
                f"{retry_requirement}\n"
                "Generate the assessment again. "
                "Because this is the LLM-only condition, "
                "there is no retrieved evidence. "
                "evidence_used and every evidence_chunk_ids "
                "field must be empty."
            )

        result = llm_client.generate(
            instructions=(
                UNGROUNDED_ASSESSOR_INSTRUCTIONS
            ),
            user_input=attempt_user_input,
            response_model=(
                LearnerAnswerAssessment
            ),
            prompt_version=(
                "ablation_llm_only_"
                "assessor_v1"
            ),
            max_output_tokens=4_000,
            metadata={
                "component": (
                    "ablation_llm_only_assessor"
                ),
                "generation_attempt": str(
                    attempt
                ),
            },
        )

        assessment = result.output

        referenced = list(
            assessment.evidence_used
        )

        for claim in assessment.claims:
            referenced.extend(
                claim.evidence_chunk_ids
            )

        for concern in (
            assessment.numerical_concerns
        ):
            referenced.extend(
                concern.evidence_chunk_ids
            )

        if not referenced:
            return assessment

        if (
            attempt
            >= STATELESS_GENERATION_MAX_ATTEMPTS
        ):
            raise RuntimeError(
                "LLM-only assessment invented "
                "evidence identifiers after retry."
            )

        retry_requirement = (
            "The previous assessment invented "
            "evidence identifiers."
        )

    raise RuntimeError(
        "LLM-only assessment failed "
        "without a valid output."
    )


def stateless_decision(
    *,
    llm_client: OpenAIStructuredClient,
    case: CaseSpec,
    initial_recommendation: Recommendation,
    turn_number: int,
    previous_question: str,
    learner_answer: str,
    assessment: LearnerAnswerAssessment,
    retrieved_evidence: list[
        HybridSearchResult
    ],
) -> tuple[
    StatelessDecision,
    list[str],
]:
    alias_to_chunk_id = {
        f"E{index}": (
            result.chunk.chunk_id
        )
        for index, result
        in enumerate(
            retrieved_evidence,
            start=1,
        )
    }

    chunk_id_to_alias = {
        chunk_id: alias
        for alias, chunk_id
        in alias_to_chunk_id.items()
    }

    if retrieved_evidence:
        context = build_evidence_context(
            retrieved_evidence,
            evidence_id_aliases=(
                chunk_id_to_alias
            ),
        )
    else:
        context = "NONE"

    issue_ids = [
        issue.issue_id
        for issue in case.material_issues
    ]

    base_user_input = (
        f"TURN_NUMBER:\n"
        f"{turn_number}\n\n"
        f"MATERIAL_ISSUE_IDS:\n"
        f"{json.dumps(issue_ids)}\n\n"
        f"INITIAL_RECOMMENDATION:\n"
        f"{initial_recommendation.model_dump_json(indent=2)}\n\n"
        f"PREVIOUS_COMMITTEE_QUESTION:\n"
        f"{previous_question}\n\n"
        f"LEARNER_ANSWER:\n"
        f"{learner_answer}\n\n"
        f"CURRENT_ASSESSMENT:\n"
        f"{json.dumps(clean_assessment_for_prompt(assessment), indent=2)}\n\n"
        f"RETRIEVED_EVIDENCE:\n"
        f"{context}"
    )

    retry_requirement = ""

    for attempt in range(
        1,
        STATELESS_GENERATION_MAX_ATTEMPTS + 1,
    ):
        attempt_user_input = base_user_input

        if retry_requirement:
            attempt_user_input = (
                f"{base_user_input}\n\n"
                "REGENERATION_REQUIREMENT:\n"
                f"{retry_requirement}\n"
                "Generate the decision again. "
                "Do not repeat the invalid output. "
                "Evidence aliases such as E1 may only "
                "appear in evidence_ids when they were "
                "explicitly supplied in RETRIEVED_EVIDENCE. "
                "Never expose evidence aliases in the "
                "natural-language question."
            )

        result = llm_client.generate(
            instructions=(
                STATELESS_DECISION_INSTRUCTIONS
            ),
            user_input=attempt_user_input,
            response_model=StatelessDecision,
            prompt_version=(
                "ablation_stateless_"
                "decision_v1"
            ),
            max_output_tokens=1_500,
            metadata={
                "component": (
                    "ablation_stateless_decision"
                ),
                "generation_attempt": str(
                    attempt
                ),
            },
        )

        decision = result.output

        validation_error: str | None = None

        invalid_aliases = (
            set(
                decision.evidence_ids
            )
            - set(
                alias_to_chunk_id
            )
        )

        if invalid_aliases:
            validation_error = (
                "Stateless baseline cited "
                "unknown evidence aliases: "
                + ", ".join(
                    sorted(
                        invalid_aliases
                    )
                )
            )

        elif (
            decision.focus_issue_id
            is not None
            and decision.focus_issue_id
            not in issue_ids
        ):
            validation_error = (
                "Stateless baseline selected "
                "unknown focus issue: "
                f"{decision.focus_issue_id}"
            )

        elif re.search(
            r"\bE\d+\b",
            decision.question,
        ):
            validation_error = (
                "Stateless baseline exposed "
                "an internal evidence alias "
                "in the natural-language question."
            )

        if validation_error is not None:
            if (
                attempt
                >= STATELESS_GENERATION_MAX_ATTEMPTS
            ):
                raise RuntimeError(
                    validation_error
                )

            retry_requirement = (
                validation_error
            )
            continue

        resolved_ids = [
            alias_to_chunk_id[alias]
            for alias in decision.evidence_ids
        ]

        return (
            decision,
            resolved_ids,
        )

    raise RuntimeError(
        "Stateless decision generation "
        "failed without a valid output."
    )


def expected_action(
    profile: dict,
    turn_number: int,
    condition: str,
) -> str | None:
    expectations = (
        profile.get(
            "expectations",
            {},
        )
    )

    turn = expectations.get(
        turn_number,
        expectations.get(
            str(
                turn_number
            ),
            {},
        ),
    )

    if not isinstance(
        turn,
        dict,
    ):
        return None

    if (
        condition == "D"
        and turn.get(
            "stateful_expected_next_action_D"
        )
    ):
        return str(
            turn[
                "stateful_expected_next_action_D"
            ]
        )

    value = turn.get(
        "stateful_expected_next_action"
    )

    if value:
        return str(
            value
        )

    return None


def run_stateful(
    *,
    condition: str,
    case: CaseSpec,
    profile: dict,
    orchestrator: (
        InvestmentCommitteeOrchestrator
    ),
    llm_log_path: Path,
    max_turns: int,
) -> tuple[
    list[dict],
    dict,
]:
    initial = (
        Recommendation.model_validate(
            profile[
                "initial_recommendation"
            ]
        )
    )

    final = (
        Recommendation.model_validate(
            profile.get(
                "final_recommendation",
                profile[
                    "initial_recommendation"
                ],
            )
        )
    )

    answers = list(
        profile[
            "turn_answers"
        ]
    )

    state = create_session(
        case
    )

    begin_initial_recommendation(
        state
    )

    submit_initial_recommendation(
        state,
        initial,
    )

    current_prompt = (
        orchestrator.opening_prompt(
            state
        )
    )

    turns: list[dict] = []

    for turn_number, answer in enumerate(
        answers[
            :max_turns
        ],
        start=1,
    ):
        start_log = (
            log_line_count(
                llm_log_path
            )
        )

        started = (
            time.perf_counter()
        )

        outcome = (
            orchestrator.process_answer(
                state=state,
                current_prompt=(
                    current_prompt
                ),
                learner_answer=(
                    str(
                        answer
                    )
                ),
            )
        )

        wall_seconds = (
            time.perf_counter()
            - started
        )

        call_logs = read_new_logs(
            llm_log_path,
            start_log,
        )

        expected = expected_action(
            profile,
            turn_number,
            condition,
        )

        actual_next = (
            outcome.next_prompt
            .action.value
        )

        turns.append(
            {
                "turn_number": (
                    turn_number
                ),
                "stage_after_turn": (
                    outcome.state
                    .stage.value
                ),
                "question": (
                    current_prompt
                    .question
                ),
                "question_action": (
                    current_prompt
                    .action.value
                ),
                "question_focus_issue_id": (
                    current_prompt
                    .focus_issue_id
                ),
                "learner_answer": (
                    str(
                        answer
                    )
                ),
                "assessment": (
                    outcome.llm_assessment
                    .model_dump(
                        mode="json"
                    )
                ),
                "engine_assessment": (
                    outcome.engine_assessment
                    .model_dump(
                        mode="json"
                    )
                ),
                "grounding": (
                    grounding_counts(
                        outcome.llm_assessment
                    )
                ),
                "assessment_evidence_ids": (
                    evidence_ids(
                        outcome
                        .assessment_evidence
                    )
                ),
                "next_action": (
                    actual_next
                ),
                "next_focus_issue_id": (
                    outcome.next_prompt
                    .focus_issue_id
                ),
                "next_question": (
                    outcome.next_prompt
                    .question
                ),
                "next_retrieved_evidence_ids": (
                    evidence_ids(
                        outcome.next_prompt
                        .evidence
                    )
                ),
                "expected_next_action": (
                    expected
                ),
                "next_action_correct": (
                    actual_next
                    == expected
                )
                if expected
                else None,
                "llm_numerical_concerns": [
                    concern.model_dump(
                        mode="json"
                    )
                    for concern
                    in (
                        outcome
                        .llm_assessment
                        .numerical_concerns
                    )
                ],
                "deterministic_numerical_results": [
                    item.model_dump(
                        mode="json"
                    )
                    for item
                    in outcome.numerical_results
                ],
                "efficiency": (
                    efficiency_summary(
                        call_logs,
                        wall_seconds,
                    )
                ),
            }
        )

        current_prompt = (
            outcome.next_prompt
        )

        if (
            current_prompt.action
            == NextAction
            .REQUEST_FINAL_RECOMMENDATION
        ):
            break

    completion_status = (
        "final_requested"
        if (
            current_prompt.action
            == NextAction
            .REQUEST_FINAL_RECOMMENDATION
        )
        else "script_exhausted"
    )

    if (
        current_prompt.action
        == NextAction
        .REQUEST_FINAL_RECOMMENDATION
    ):
        submit_final_recommendation(
            state,
            final,
        )

    summary = {
        "completion_status": (
            completion_status
        ),
        "simulation_complete": (
            state.simulation_complete
        ),
        "turns_completed": (
            state.turn_number
        ),
        "final_stage": (
            state.stage.value
        ),
        "initial_recommendation": (
            initial.model_dump(
                mode="json"
            )
        ),
        "final_recommendation": (
            final.model_dump(
                mode="json"
            )
        ),
        "state": (
            state.model_dump(
                mode="json"
            )
        ),
    }

    return (
        turns,
        summary,
    )


def run_stateless(
    *,
    condition: str,
    case: CaseSpec,
    profile: dict,
    llm_client: (
        OpenAIStructuredClient
    ),
    retriever: (
        HybridEvidenceRetriever
        | None
    ),
    llm_log_path: Path,
    max_turns: int,
) -> tuple[
    list[dict],
    dict,
]:
    initial = (
        Recommendation.model_validate(
            profile[
                "initial_recommendation"
            ]
        )
    )

    final = (
        Recommendation.model_validate(
            profile.get(
                "final_recommendation",
                profile[
                    "initial_recommendation"
                ],
            )
        )
    )

    answers = list(
        profile[
            "turn_answers"
        ]
    )

    current_question = (
        OPENING_THESIS_QUESTION
    )

    current_action = (
        NextAction
        .ASK_OPENING_THESIS
    )

    current_focus = None

    turns: list[dict] = []

    forced_by_cap = False

    for turn_number, answer in enumerate(
        answers[
            :max_turns
        ],
        start=1,
    ):
        start_log = (
            log_line_count(
                llm_log_path
            )
        )

        started = (
            time.perf_counter()
        )

        if condition == "B":
            if retriever is None:
                raise RuntimeError(
                    "Condition B requires retrieval."
                )

            assessment_evidence = (
                retriever.search(
                    
                        "Committee question: "
                        f"{current_question}\n"
                        "Learner answer: "
                        f"{answer}"
                    
                )
            )

            assessor = (
                LearnerAnswerAssessor(
                    llm_client=llm_client
                )
            )

            assessment = (
                assessor.assess(
                    committee_question=(
                        current_question
                    ),
                    learner_answer=(
                        str(
                            answer
                        )
                    ),
                    retrieved_evidence=(
                        assessment_evidence
                    ),
                    material_issue_ids=[
                        issue.issue_id
                        for issue
                        in case.material_issues
                    ],
                    simulation_stage=(
                        "stateless"
                    ),
                )
                .output
            )

        else:
            assessment_evidence = []

            assessment = (
                assess_llm_only(
                    llm_client=(
                        llm_client
                    ),
                    case=case,
                    initial_recommendation=(
                        initial
                    ),
                    question=(
                        current_question
                    ),
                    learner_answer=(
                        str(
                            answer
                        )
                    ),
                )
            )

        if (
            turn_number
            >= max_turns
        ):
            decision = StatelessDecision(
                next_action=(
                    NextAction
                    .REQUEST_FINAL_RECOMMENDATION
                ),
                focus_issue_id=None,
                question=(
                    FINAL_RECOMMENDATION_QUESTION
                ),
                evidence_ids=[],
                rationale=(
                    "Maximum-question guard reached."
                ),
            )

            next_evidence = []

            resolved_next_evidence = []

            forced_by_cap = True

        else:
            if condition == "B":
                if retriever is None:
                    raise RuntimeError(
                        "Condition B requires retrieval."
                    )

                next_evidence = (
                    retriever.search(
                        
                            "Investment committee "
                            "follow-up. "
                            "Previous question: "
                            f"{current_question} "
                            "Learner answer: "
                            f"{answer}"
                        
                    )
                )

            else:
                next_evidence = []

            (
                decision,
                resolved_next_evidence,
            ) = stateless_decision(
                llm_client=llm_client,
                case=case,
                initial_recommendation=(
                    initial
                ),
                turn_number=(
                    turn_number
                ),
                previous_question=(
                    current_question
                ),
                learner_answer=(
                    str(
                        answer
                    )
                ),
                assessment=assessment,
                retrieved_evidence=(
                    next_evidence
                ),
            )

        wall_seconds = (
            time.perf_counter()
            - started
        )

        call_logs = read_new_logs(
            llm_log_path,
            start_log,
        )

        turns.append(
            {
                "turn_number": (
                    turn_number
                ),
                "stage_after_turn": None,
                "question": (
                    current_question
                ),
                "question_action": (
                    current_action.value
                ),
                "question_focus_issue_id": (
                    current_focus
                ),
                "learner_answer": (
                    str(
                        answer
                    )
                ),
                "assessment": (
                    assessment.model_dump(
                        mode="json"
                    )
                ),
                "engine_assessment": None,
                "grounding": (
                    grounding_counts(
                        assessment
                    )
                ),
                "assessment_evidence_ids": (
                    evidence_ids(
                        assessment_evidence
                    )
                ),
                "next_action": (
                    decision
                    .next_action
                    .value
                ),
                "next_focus_issue_id": (
                    decision.focus_issue_id
                ),
                "next_question": (
                    decision.question
                ),
                "next_retrieved_evidence_ids": (
                    evidence_ids(
                        next_evidence
                    )
                ),
                "next_question_cited_evidence_ids": (
                    resolved_next_evidence
                ),
                "expected_next_action": None,
                "next_action_correct": None,
                "llm_numerical_concerns": [
                    concern.model_dump(
                        mode="json"
                    )
                    for concern
                    in (
                        assessment
                        .numerical_concerns
                    )
                ],
                "deterministic_numerical_results": [],
                "efficiency": (
                    efficiency_summary(
                        call_logs,
                        wall_seconds,
                    )
                ),
            }
        )

        current_question = (
            decision.question
        )

        current_action = (
            decision.next_action
        )

        current_focus = (
            decision.focus_issue_id
        )

        if (
            current_action
            == NextAction
            .REQUEST_FINAL_RECOMMENDATION
        ):
            break

    summary = {
        "completion_status": (
            "final_requested"
        ),
        "simulation_complete": True,
        "turns_completed": (
            len(
                turns
            )
        ),
        "final_stage": (
            "final_recommendation"
        ),
        "final_forced_by_max_turn_guard": (
            forced_by_cap
        ),
        "initial_recommendation": (
            initial.model_dump(
                mode="json"
            )
        ),
        "final_recommendation": (
            final.model_dump(
                mode="json"
            )
        ),
        "state": None,
    }

    return (
        turns,
        summary,
    )


def selected_values(
    value: str,
    available: list[str],
) -> list[str]:
    if value == "all":
        return available

    return [
        value
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run Northstar A/B/C/D "
            "ablation experiments."
        )
    )

    parser.add_argument(
        "--condition",
        choices=[
            "A",
            "B",
            "C",
            "D",
            "all",
        ],
        default="D",
    )

    parser.add_argument(
        "--profile",
        default="strong_evidence",
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=2025,
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    args = parser.parse_args()

    if args.repeats < 1:
        raise ValueError(
            "--repeats must be at least 1."
        )

    config = load_yaml(
        CONFIG_PATH
    )

    profiles_payload = load_yaml(
        PROFILES_PATH
    )

    profiles = (
        profiles_payload[
            "profiles"
        ]
    )

    profile_names = list(
        profiles
    )

    if (
        args.profile != "all"
        and args.profile
        not in profiles
    ):
        raise KeyError(
            "Unknown profile: "
            f"{args.profile}"
        )

    conditions = selected_values(
        args.condition,
        [
            "A",
            "B",
            "C",
            "D",
        ],
    )

    chosen_profiles = (
        selected_values(
            args.profile,
            profile_names,
        )
    )

    planned_runs = (
        len(
            conditions
        )
        * len(
            chosen_profiles
        )
        * args.repeats
    )

    print(
        "Conditions:",
        ", ".join(
            conditions
        ),
    )

    print(
        "Profiles:",
        ", ".join(
            chosen_profiles
        ),
    )

    print(
        "Repeats:",
        args.repeats,
    )

    print(
        "Planned runs:",
        planned_runs,
    )

    if args.dry_run:
        print(
            "Dry run complete. "
            "No models or API calls were loaded."
        )
        return

    random.seed(
        args.seed
    )

    np.random.seed(
        args.seed
    )

    settings = (
        Settings.from_environment()
    )

    case_path = (
        PROJECT_ROOT
        / str(
            config[
                "case_path"
            ]
        )
    )

    case = load_case(
        case_path
    )

    max_turns = int(
        config.get(
            "max_turns",
            case.maximum_questions,
        )
    )

    llm_client = (
        OpenAIStructuredClient
        .from_environment(
            settings.project_root
        )
    )

    llm_log_path = (
        llm_client.log_path
    )

    needs_retrieval = any(
        condition
        in {
            "B",
            "C",
            "D",
        }
        for condition
        in conditions
    )

    retriever = (
        build_retriever(
            settings
        )
        if needs_retrieval
        else None
    )

    assessor = (
        LearnerAnswerAssessor(
            llm_client=llm_client
        )
    )

    question_generator = (
        PortfolioManagerQuestionGenerator(
            llm_client=llm_client
        )
    )

    numerical_service = None

    if "D" in conditions:
        numerical_service = (
            NumericalVerificationService(
                extractor=(
                    NumericalClaimExtractor(
                        llm_client=(
                            llm_client
                        )
                    )
                ),
                fact_set=(
                    load_fact_set(
                        settings
                    )
                ),
            )
        )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for condition in conditions:
        condition_config = (
            config[
                "conditions"
            ][
                condition
            ]
        )

        orchestrator = None

        if (
            condition
            in {
                "C",
                "D",
            }
        ):
            if retriever is None:
                raise RuntimeError(
                    "Stateful conditions "
                    "require retrieval."
                )

            orchestrator = (
                InvestmentCommitteeOrchestrator(
                    case=case,
                    retriever=retriever,
                    assessor=assessor,
                    question_generator=(
                        question_generator
                    ),
                    numerical_service=(
                        numerical_service
                        if condition == "D"
                        else None
                    ),
                )
            )

        for profile_name in (
            chosen_profiles
        ):
            profile = (
                profiles[
                    profile_name
                ]
            )

            for repeat_index in range(
                1,
                args.repeats + 1,
            ):
                run_id = (
                    f"{condition}-"
                    f"{profile_name}-"
                    f"r{repeat_index}-"
                    f"{uuid4().hex[:8]}"
                )

                print(
                    f"Running {run_id} ..."
                )

                started_at = (
                    datetime.now(
                        UTC
                    ).isoformat()
                )

                if (
                    condition
                    in {
                        "C",
                        "D",
                    }
                ):
                    if orchestrator is None:
                        raise RuntimeError(
                            "Missing orchestrator."
                        )

                    (
                        turns,
                        summary,
                    ) = run_stateful(
                        condition=(
                            condition
                        ),
                        case=case,
                        profile=profile,
                        orchestrator=(
                            orchestrator
                        ),
                        llm_log_path=(
                            llm_log_path
                        ),
                        max_turns=(
                            max_turns
                        ),
                    )

                else:
                    (
                        turns,
                        summary,
                    ) = run_stateless(
                        condition=(
                            condition
                        ),
                        case=case,
                        profile=profile,
                        llm_client=(
                            llm_client
                        ),
                        retriever=(
                            retriever
                            if condition == "B"
                            else None
                        ),
                        llm_log_path=(
                            llm_log_path
                        ),
                        max_turns=(
                            max_turns
                        ),
                    )

                payload = {
                    "metadata": {
                        "experiment_name": (
                            config[
                                "experiment_name"
                            ]
                        ),
                        "run_id": (
                            run_id
                        ),
                        "condition": (
                            condition
                        ),
                        "condition_config": (
                            condition_config
                        ),
                        "case_id": (
                            case.case_id
                        ),
                        "analyst_profile": (
                            profile_name
                        ),
                        "repeat_index": (
                            repeat_index
                        ),
                        "python_seed": (
                            args.seed
                        ),
                        "llm_seed_supported": (
                            False
                        ),
                        "requested_model": (
                            llm_client.model
                        ),
                        "timestamp_utc": (
                            started_at
                        ),
                        "git_commit": (
                            git_commit()
                        ),
                        "ablation_config_sha256": (
                            sha256_file(
                                CONFIG_PATH
                            )
                        ),
                        "profiles_sha256": (
                            sha256_file(
                                PROFILES_PATH
                            )
                        ),
                    },
                    "turns": (
                        turns
                    ),
                    "summary": (
                        summary
                    ),
                }

                output_path = (
                    RESULTS_DIR
                    / f"{run_id}.json"
                )

                output_path.write_text(
                    json.dumps(
                        payload,
                        indent=2,
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )

                print(
                    "Saved:",
                    output_path.relative_to(
                        PROJECT_ROOT
                    ),
                )


if __name__ == "__main__":
    main()
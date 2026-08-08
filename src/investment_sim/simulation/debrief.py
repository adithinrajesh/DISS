from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml
from pydantic import ValidationError

from investment_sim.config import Settings
from investment_sim.data.filing_downloader import (
    calculate_sha256,
)
from investment_sim.financials.numerical_service import (
    NumericalVerificationService,
)
from investment_sim.financials.xbrl_facts import (
    FinancialFactSet,
)
from investment_sim.llm.answer_assessor import (
    LearnerAnswerAssessor,
)
from investment_sim.llm.numerical_claim_extractor import (
    NumericalClaimExtractor,
)
from investment_sim.llm.openai_client import (
    OpenAIStructuredClient,
)
from investment_sim.llm.question_generator import (
    PortfolioManagerQuestionGenerator,
)
from investment_sim.retrieval.bm25_index import (
    BM25Index,
)
from investment_sim.retrieval.dense_index import (
    DenseIndex,
)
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
    NextAction,
    Recommendation,
)
from investment_sim.simulation.debrief import (
    build_simulation_debrief,
)
from investment_sim.simulation.orchestrator import (
    InvestmentCommitteeOrchestrator,
)
from investment_sim.simulation.state_engine import (
    begin_initial_recommendation,
    create_session,
    submit_final_recommendation,
    submit_initial_recommendation,
)


CASE_ID = "northstar_technology_fy2025"

DOCUMENT_ID = (
    "northstar_technology_fy2025."
    "10k.0000950170-25-100235"
)


def load_json(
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


def load_case(
    path: Path,
) -> CaseSpec:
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

    return CaseSpec.model_validate(
        payload
    )


def load_financial_fact_set(
    *,
    settings: Settings,
) -> FinancialFactSet:
    facts_path = (
        settings.project_root
        / "data"
        / "processed"
        / "financial_facts"
        / "northstar_fy2025.json"
    )

    if not facts_path.exists():
        raise FileNotFoundError(
            "Structured financial fact set was not found: "
            f"{facts_path}. Run "
            "python scripts/build_northstar_financial_facts.py "
            "first."
        )

    return (
        FinancialFactSet
        .model_validate_json(
            facts_path.read_text(
                encoding="utf-8"
            )
        )
    )


def prompt_recommendation(
    label: str,
) -> Recommendation:
    """
    Prompt for a Recommendation using the project's
    actual Pydantic schema.
    """

    print()
    print("=" * 72)
    print(label)
    print("=" * 72)
    print()

    print(
        "Enter a JSON object matching the "
        "Recommendation schema."
    )
    print()
    print("Schema:")
    print(
        json.dumps(
            Recommendation.model_json_schema(),
            indent=2,
        )
    )
    print()

    while True:
        raw = input(
            "Recommendation JSON> "
        ).strip()

        try:
            return (
                Recommendation
                .model_validate_json(raw)
            )
        except ValidationError as error:
            print()
            print(
                "That recommendation does not "
                "match the schema."
            )
            print(error)
            print()
            print(
                "Please correct the JSON and try again."
            )


def build_retriever(
    *,
    settings: Settings,
) -> HybridEvidenceRetriever:
    manifest_path = (
        settings.project_root
        / "data"
        / "manifests"
        / CASE_ID
        / f"{DOCUMENT_ID}.dense_index.json"
    )

    manifest = (
        DenseIndexManifest.model_validate(
            load_json(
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
            load_json(
                chunks_path
            )
        )
    )

    embeddings = np.load(
        embeddings_path,
        allow_pickle=False,
    )

    dense_index = DenseIndex(
        chunks=collection.chunks,
        embeddings=embeddings,
    )

    sparse_index = BM25Index(
        chunks=collection.chunks,
    )

    embedder = SentenceTransformerEmbedder(
        model_name=manifest.model_name,
    )

    return HybridEvidenceRetriever(
        dense_index=dense_index,
        sparse_index=sparse_index,
        embedder=embedder,
        candidate_k=20,
        top_k=5,
    )


def print_case(
    case: CaseSpec,
) -> None:
    print()
    print("=" * 72)
    print("NORTHSTAR TECHNOLOGY GROUP")
    print("INVESTMENT COMMITTEE SIMULATION")
    print("=" * 72)

    print()
    print(
        f"Case ID: {case.case_id}"
    )

    print(
        f"Maximum committee questions: "
        f"{case.maximum_questions}"
    )

    print()
    print("Material issues:")

    for issue in sorted(
        case.material_issues,
        key=lambda item: item.priority,
    ):
        title = (
            getattr(
                issue,
                "title",
                None,
            )
            or getattr(
                issue,
                "name",
                None,
            )
            or issue.issue_id
        )

        print(
            f"  {issue.priority}. "
            f"{title} "
            f"[{issue.issue_id}]"
        )

    print()


def print_assessment(
    outcome,
) -> None:
    assessment = (
        outcome.llm_assessment
    )

    print()
    print("-" * 72)
    print("SYSTEM ASSESSMENT")
    print("-" * 72)

    print(
        "Question addressed: "
        f"{assessment.question_addressed}"
    )

    print(
        "Evidence quality: "
        f"{assessment.evidence_quality_score}/4"
    )

    print(
        "Reasoning depth: "
        f"{assessment.reasoning_depth_score}/4"
    )

    print(
        "Issues addressed: "
        + (
            ", ".join(
                assessment.addressed_issue_ids
            )
            or "none"
        )
    )

    print()
    print("Claims:")

    for claim in assessment.claims:
        print(
            f"  [{claim.status}] "
            f"{claim.claim}"
        )

    if assessment.reasoning_gaps:
        print()
        print("Reasoning gaps:")

        for gap in assessment.reasoning_gaps:
            print(
                f"  - {gap}"
            )

    if assessment.numerical_concerns:
        print()
        print("LLM numerical concerns:")

        for concern in (
            assessment.numerical_concerns
        ):
            print(
                f"  [{concern.severity}] "
                f"{concern.concern}"
            )

    if outcome.numerical_results:
        print()
        print(
            "Deterministic numerical verification:"
        )

        for result in (
            outcome.numerical_results
        ):
            print(
                f"  [{result.status}] "
                f"{result.claim_text}"
            )

            if (
                result.expected_value
                is not None
                and result.expected_unit
                is not None
            ):
                print(
                    "    Expected: "
                    f"{result.expected_value:,.3f} "
                    f"{result.expected_unit}"
                )

            if result.source_fact_ids:
                print(
                    "    Source facts: "
                    + ", ".join(
                        result.source_fact_ids
                    )
                )

    print()
    print(
        "State after turn: "
        f"{outcome.state.stage.value}"
    )

    print(
        "Questions completed: "
        f"{outcome.state.turn_number}/"
        f"{outcome.state.maximum_questions}"
    )


def save_session(
    *,
    settings: Settings,
    state,
) -> Path:
    output_directory = (
        settings.project_root
        / "evaluation"
        / "sessions"
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        output_directory
        / f"{state.session_id}.json"
    )

    output_path.write_text(
        state.model_dump_json(
            indent=2
        ),
        encoding="utf-8",
    )

    return output_path


def save_debrief(
    *,
    session_path: Path,
    debrief,
) -> Path:
    debrief_path = (
        session_path.with_name(
            f"{session_path.stem}.debrief.json"
        )
    )

    debrief_path.write_text(
        debrief.model_dump_json(
            indent=2
        ),
        encoding="utf-8",
    )

    return debrief_path


def main() -> None:
    settings = (
        Settings.from_environment()
    )

    case_path = (
        settings.project_root
        / "data"
        / "cases"
        / "microsoft_fy2025.yaml"
    )

    case = load_case(
        case_path
    )

    print_case(
        case
    )

    print(
        "Loading retrieval system..."
    )

    retriever = build_retriever(
        settings=settings
    )

    print(
        "Loading structured financial facts..."
    )

    fact_set = (
        load_financial_fact_set(
            settings=settings
        )
    )

    print(
        "Loading OpenAI client..."
    )

    llm_client = (
        OpenAIStructuredClient
        .from_environment(
            settings.project_root
        )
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

    numerical_extractor = (
        NumericalClaimExtractor(
            llm_client=llm_client
        )
    )

    numerical_service = (
        NumericalVerificationService(
            extractor=(
                numerical_extractor
            ),
            fact_set=fact_set,
        )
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
            ),
        )
    )

    state = create_session(
        case
    )

    begin_initial_recommendation(
        state
    )

    initial_recommendation = (
        prompt_recommendation(
            "INITIAL RECOMMENDATION"
        )
    )

    submit_initial_recommendation(
        state,
        initial_recommendation,
    )

    current_prompt = (
        orchestrator.opening_prompt(
            state
        )
    )

    while True:
        print()
        print("=" * 72)
        print(
            f"PORTFOLIO MANAGER "
            f"[{state.stage.value}]"
        )
        print("=" * 72)
        print()

        print(
            current_prompt.question
        )

        print()

        learner_answer = input(
            "Your answer> "
        ).strip()

        if not learner_answer:
            print(
                "Please provide an answer."
            )
            continue

        outcome = (
            orchestrator.process_answer(
                state=state,
                current_prompt=(
                    current_prompt
                ),
                learner_answer=(
                    learner_answer
                ),
            )
        )

        state = outcome.state

        print_assessment(
            outcome
        )

        current_prompt = (
            outcome.next_prompt
        )

        print()

        print(
            "Next policy action: "
            f"{current_prompt.action.value}"
        )

        if (
            current_prompt.action
            == NextAction
            .REQUEST_FINAL_RECOMMENDATION
        ):
            print()
            print(
                current_prompt.question
            )
            break

    final_recommendation = (
        prompt_recommendation(
            "FINAL RECOMMENDATION"
        )
    )

    submit_final_recommendation(
        state,
        final_recommendation,
    )

    debrief = (
        build_simulation_debrief(
            state
        )
    )

    output_path = save_session(
        settings=settings,
        state=state,
    )

    debrief_path = save_debrief(
        session_path=output_path,
        debrief=debrief,
    )

    print()
    print("=" * 72)
    print("SIMULATION COMPLETE")
    print("=" * 72)

    print()
    print(
        f"Session ID: "
        f"{state.session_id}"
    )

    print(
        f"Total committee turns: "
        f"{state.turn_number}"
    )

    print(
        f"Final stage: "
        f"{state.stage.value}"
    )

    print()
    print("Initial recommendation:")

    print(
        state.initial_recommendation
        .model_dump_json(
            indent=2
        )
    )

    print()
    print("Final recommendation:")

    print(
        state.final_recommendation
        .model_dump_json(
            indent=2
        )
    )

    print()
    print("Debrief:")

    print(
        debrief.model_dump_json(
            indent=2
        )
    )

    print()

    print(
        f"Session saved to: "
        f"{output_path}"
    )

    print(
        f"Debrief saved to: "
        f"{debrief_path}"
    )


if __name__ == "__main__":
    main()
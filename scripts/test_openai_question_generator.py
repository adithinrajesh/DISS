from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from investment_sim.config import Settings
from investment_sim.data.filing_downloader import (
    calculate_sha256,
)
from investment_sim.llm.answer_assessor import (
    LearnerAnswerAssessor,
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
from investment_sim.retrieval.hybrid_retriever import (
    reciprocal_rank_fusion,
)
from investment_sim.schemas import (
    ChunkCollection,
    DenseIndexManifest,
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


def main() -> None:
    settings = Settings.from_environment()

    manifest_path = (
        settings.project_root
        / "data"
        / "manifests"
        / CASE_ID
        / f"{DOCUMENT_ID}.dense_index.json"
    )

    manifest = DenseIndexManifest.model_validate(
        load_json(
            manifest_path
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

    collection = ChunkCollection.model_validate(
        load_json(
            chunks_path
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

    committee_question = (
        "How could cloud and AI "
        "infrastructure spending affect "
        "operating margins?"
    )

    learner_answer = (
        "AI infrastructure costs are temporary "
        "and should expand operating margins "
        "immediately as demand grows."
    )

    dense_results = dense_index.search(
        query=committee_question,
        embedder=embedder,
        top_k=20,
    )

    sparse_results = sparse_index.search(
        query=committee_question,
        top_k=20,
    )

    evidence = reciprocal_rank_fusion(
        dense_results=dense_results,
        sparse_results=sparse_results,
        top_k=5,
    )

    client = (
        OpenAIStructuredClient
        .from_environment(
            settings.project_root
        )
    )

    assessor = LearnerAnswerAssessor(
        llm_client=client
    )

    assessment_result = assessor.assess(
        committee_question=committee_question,
        learner_answer=learner_answer,
        retrieved_evidence=evidence,
        material_issue_ids=[
            "capex_returns",
            "margin_pressure",
            "growth_concentration",
        ],
        simulation_stage=(
            "risk_challenge"
        ),
    )

    generator = (
        PortfolioManagerQuestionGenerator(
            llm_client=client
        )
    )

    question_result = generator.generate(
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
            committee_question
        ),
        learner_answer=(
            learner_answer
        ),
        assessment=(
            assessment_result.output
        ),
        retrieved_evidence=evidence,
    )

    print("Learner answer:")
    print(learner_answer)
    print()

    print("Assessment:")
    print(
        assessment_result.output
        .model_dump_json(
            indent=2
        )
    )
    print()

    print("Python-selected action:")
    print(
        "challenge_contradiction"
    )
    print()

    print("Generated PM question:")
    print(
        question_result.output.question
    )
    print()

    print("Evidence IDs:")
    for evidence_id in (
        question_result.output
        .evidence_chunk_ids
    ):
        print(
            f"- {evidence_id}"
        )

    print()
    print(
        "Internal rationale:"
    )
    print(
        question_result.output.rationale
    )

    print()
    print(
        f"Question tokens: "
        f"{question_result.usage.total_tokens}"
    )
    print(
        f"Question latency: "
        f"{question_result.latency_seconds:.3f}s"
    )


if __name__ == "__main__":
    main()
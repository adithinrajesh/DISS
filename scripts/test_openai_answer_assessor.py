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

    embedder = (
        SentenceTransformerEmbedder(
            model_name=(
                manifest.model_name
            ),
        )
    )

    committee_question = (
        "How could cloud and AI "
        "infrastructure spending affect "
        "operating margins?"
    )

    learner_answer = (
        "I think the investment is bullish. "
        "AI infrastructure costs are temporary "
        "and should expand operating margins "
        "immediately as demand grows. I do not "
        "see a significant downside if AI demand "
        "remains strong."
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

    print("Retrieved evidence:")
    print()

    for result in evidence:
        print(
            f"{result.rank}. "
            f"Item {result.chunk.item_code} | "
            f"{result.chunk.chunk_id}"
        )

    print()
    print("Assessing learner answer...")
    print()

    llm_client = (
        OpenAIStructuredClient
        .from_environment(
            settings.project_root
        )
    )

    assessor = LearnerAnswerAssessor(
        llm_client=llm_client
    )

    result = assessor.assess(
        committee_question=(
            committee_question
        ),
        learner_answer=(
            learner_answer
        ),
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

    assessment = result.output

    print("Assessment complete.")
    print()
    print(
        assessment.model_dump_json(
            indent=2
        )
    )

    print()
    print(
        f"Latency: "
        f"{result.latency_seconds:.3f}s"
    )
    print(
        f"Tokens: "
        f"{result.usage.total_tokens}"
    )
    print(
        f"Request ID: "
        f"{result.request_id}"
    )


if __name__ == "__main__":
    main()
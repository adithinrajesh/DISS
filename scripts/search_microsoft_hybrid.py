from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from investment_sim.config import Settings
from investment_sim.data.filing_downloader import (
    calculate_sha256,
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


def load_json(path: Path) -> dict:
    """Load a JSON object."""

    payload = json.loads(
        path.read_text(encoding="utf-8")
    )

    if not isinstance(payload, dict):
        raise TypeError(
            f"Expected a JSON object: {path}"
        )

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Search Microsoft prose evidence using "
            "dense and BM25 retrieval."
        )
    )

    parser.add_argument(
        "query",
        nargs="?",
        default=(
            "What factors affected operating margin "
            "during the financial year?"
        ),
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--candidate-k",
        type=int,
        default=20,
    )

    arguments = parser.parse_args()

    if arguments.candidate_k < arguments.top_k:
        raise ValueError(
            "candidate-k must be at least top-k."
        )

    settings = Settings.from_environment()

    manifest_path = (
        settings.project_root
        / "data"
        / "manifests"
        / CASE_ID
        / f"{DOCUMENT_ID}.dense_index.json"
    )

    manifest = DenseIndexManifest.model_validate(
        load_json(manifest_path)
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
        calculate_sha256(embeddings_path)
        != manifest.embeddings_sha256
    ):
        raise RuntimeError(
            "Dense embedding checksum mismatch."
        )

    collection = ChunkCollection.model_validate(
        load_json(chunks_path)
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

    dense_results = dense_index.search(
        query=arguments.query,
        embedder=embedder,
        top_k=arguments.candidate_k,
    )

    sparse_results = sparse_index.search(
        query=arguments.query,
        top_k=arguments.candidate_k,
    )

    hybrid_results = reciprocal_rank_fusion(
        dense_results=dense_results,
        sparse_results=sparse_results,
        top_k=arguments.top_k,
    )

    print(f"Query: {arguments.query}")
    print()

    for result in hybrid_results:
        dense_rank = (
            str(result.dense_rank)
            if result.dense_rank is not None
            else "-"
        )

        sparse_rank = (
            str(result.sparse_rank)
            if result.sparse_rank is not None
            else "-"
        )

        excerpt = " ".join(
            result.chunk.text.split()
        )[:600]

        print(
            f"{result.rank}. "
            f"fusion={result.fusion_score:.6f} | "
            f"dense_rank={dense_rank} | "
            f"bm25_rank={sparse_rank} | "
            f"Item {result.chunk.item_code}"
        )
        print(result.chunk.chunk_id)
        print(excerpt)
        print()


if __name__ == "__main__":
    main()
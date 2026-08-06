from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from investment_sim.config import Settings
from investment_sim.data.filing_downloader import (
    calculate_sha256,
)
from investment_sim.retrieval.dense_index import (
    DenseIndex,
)
from investment_sim.retrieval.embedding_model import (
    SentenceTransformerEmbedder,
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
            "Search Microsoft FY2025 prose chunks "
            "using dense retrieval."
        )
    )

    parser.add_argument(
        "query",
        nargs="?",
        default=(
            "How could elevated capital expenditure "
            "affect free cash flow and investment returns?"
        ),
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
    )

    arguments = parser.parse_args()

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

    actual_checksum = calculate_sha256(
        embeddings_path
    )

    if (
        actual_checksum
        != manifest.embeddings_sha256
    ):
        raise RuntimeError(
            "Dense embedding file checksum does not "
            "match the committed manifest."
        )

    collection = ChunkCollection.model_validate(
        load_json(chunks_path)
    )

    embeddings = np.load(
        embeddings_path,
        allow_pickle=False,
    )

    index = DenseIndex(
        chunks=collection.chunks,
        embeddings=embeddings,
    )

    embedder = SentenceTransformerEmbedder(
        model_name=manifest.model_name,
    )

    results = index.search(
        query=arguments.query,
        embedder=embedder,
        top_k=arguments.top_k,
    )

    print(f"Query: {arguments.query}")
    print()

    for result in results:
        excerpt = " ".join(
            result.chunk.text.split()
        )[:500]

        print(
            f"{result.rank}. "
            f"score={result.score:.4f} | "
            f"Item {result.chunk.item_code} | "
            f"{result.chunk.chunk_id}"
        )
        print(excerpt)
        print()


if __name__ == "__main__":
    main()
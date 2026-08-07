from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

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
    RetrievalGoldDataset,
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
            f"Expected JSON object: {path}"
        )

    return payload


def load_yaml(path: Path) -> dict:
    """Load a YAML object."""

    payload = yaml.safe_load(
        path.read_text(encoding="utf-8")
    )

    if not isinstance(payload, dict):
        raise TypeError(
            f"Expected YAML object: {path}"
        )

    return payload


def main() -> None:
    settings = Settings.from_environment()

    gold_path = (
        settings.project_root
        / "data"
        / "gold"
        / "retrieval"
        / "northstar_fy2025.yaml"
    )

    gold_dataset = (
        RetrievalGoldDataset.model_validate(
            load_yaml(gold_path)
        )
    )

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
            "Embedding checksum mismatch."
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

    chunk_lookup = {
        chunk.chunk_id: chunk
        for chunk in collection.chunks
    }

    output_lines = [
        "# Retrieval annotation report",
        "",
        (
            "Mark a chunk relevant only when it directly "
            "answers a material part of the question."
        ),
        "",
        (
            "Candidates are pooled from dense, BM25, and "
            "hybrid retrieval to reduce single-system bias."
        ),
        "",
    ]

    for gold_query in gold_dataset.queries:
        dense_results = dense_index.search(
            query=gold_query.query,
            embedder=embedder,
            top_k=10,
        )

        sparse_results = sparse_index.search(
            query=gold_query.query,
            top_k=10,
        )

        hybrid_results = reciprocal_rank_fusion(
            dense_results=dense_results,
            sparse_results=sparse_results,
            top_k=15,
        )

        dense_ranks = {
            result.chunk.chunk_id: result.rank
            for result in dense_results
        }

        sparse_ranks = {
            result.chunk.chunk_id: result.rank
            for result in sparse_results
        }

        hybrid_ranks = {
            result.chunk.chunk_id: result.rank
            for result in hybrid_results
        }

        pooled_chunk_ids: list[str] = []

        for result_group in (
            hybrid_results,
            dense_results,
            sparse_results,
        ):
            for result in result_group:
                chunk_id = result.chunk.chunk_id

                if chunk_id not in pooled_chunk_ids:
                    pooled_chunk_ids.append(
                        chunk_id
                    )

        output_lines.extend(
            [
                f"## {gold_query.query_id}",
                "",
                f"**Question:** {gold_query.query}",
                "",
                (
                    "**Expected items:** "
                    + ", ".join(
                        gold_query.expected_item_codes
                    )
                ),
                "",
                f"**Notes:** {gold_query.notes}",
                "",
            ]
        )

        for chunk_id in pooled_chunk_ids[:20]:
            chunk = chunk_lookup[chunk_id]

            excerpt = " ".join(
                chunk.text.split()
            )[:900]

            excerpt = excerpt.replace(
                "|",
                "\\|",
            )

            output_lines.extend(
                [
                    f"### {chunk_id}",
                    "",
                    (
                        f"- Item: {chunk.item_code}"
                    ),
                    (
                        "- Dense rank: "
                        f"{dense_ranks.get(chunk_id, '-')}"
                    ),
                    (
                        "- BM25 rank: "
                        f"{sparse_ranks.get(chunk_id, '-')}"
                    ),
                    (
                        "- Hybrid rank: "
                        f"{hybrid_ranks.get(chunk_id, '-')}"
                    ),
                    "",
                    excerpt,
                    "",
                    (
                        "**Relevant:** "
                        "`yes` / `no`"
                    ),
                    "",
                ]
            )

    output_directory = (
        settings.project_root
        / "artifacts"
        / "retrieval"
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        output_directory
        / "northstar_annotation_report.md"
    )

    output_path.write_text(
        "\n".join(output_lines),
        encoding="utf-8",
    )

    print(
        "Annotation report created:"
    )
    print(output_path)


if __name__ == "__main__":
    main()
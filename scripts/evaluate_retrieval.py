from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import yaml

from investment_sim.config import Settings
from investment_sim.data.filing_downloader import (
    calculate_sha256,
)
from investment_sim.evaluation.retrieval_metrics import (
    evaluate_ranking,
    summarise_metrics,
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
    RetrievalEvaluationSummary,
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


def print_summary(
    summary: RetrievalEvaluationSummary,
) -> None:
    """Print one compact evaluation row."""

    print(
        f"{summary.retriever_name:<8} | "
        f"MRR {summary.mean_reciprocal_rank:.3f} | "
        f"R@1 {summary.mean_recall_at_1:.3f} | "
        f"R@3 {summary.mean_recall_at_3:.3f} | "
        f"R@5 {summary.mean_recall_at_5:.3f} | "
        f"S@1 {summary.success_rate_at_1:.3f} | "
        f"S@5 {summary.success_rate_at_5:.3f}"
    )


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

    unlabelled_queries = [
        query.query_id
        for query in gold_dataset.queries
        if not query.relevant_chunk_ids
    ]

    if unlabelled_queries:
        raise RuntimeError(
            "Gold labels are missing for: "
            + ", ".join(unlabelled_queries)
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

    known_chunk_ids = {
        chunk.chunk_id
        for chunk in collection.chunks
    }

    unknown_labels = [
        chunk_id
        for query in gold_dataset.queries
        for chunk_id in query.relevant_chunk_ids
        if chunk_id not in known_chunk_ids
    ]

    if unknown_labels:
        raise RuntimeError(
            "Gold labels reference unknown chunks: "
            + ", ".join(
                sorted(
                    set(unknown_labels)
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

    dense_metrics = []
    sparse_metrics = []
    hybrid_metrics = []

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
            dense_results=dense_index.search(
                query=gold_query.query,
                embedder=embedder,
                top_k=20,
            ),
            sparse_results=sparse_index.search(
                query=gold_query.query,
                top_k=20,
            ),
            top_k=10,
        )

        dense_metrics.append(
            evaluate_ranking(
                query_id=gold_query.query_id,
                retrieved_chunk_ids=[
                    result.chunk.chunk_id
                    for result in dense_results
                ],
                relevant_chunk_ids=(
                    gold_query.relevant_chunk_ids
                ),
            )
        )

        sparse_metrics.append(
            evaluate_ranking(
                query_id=gold_query.query_id,
                retrieved_chunk_ids=[
                    result.chunk.chunk_id
                    for result in sparse_results
                ],
                relevant_chunk_ids=(
                    gold_query.relevant_chunk_ids
                ),
            )
        )

        hybrid_metrics.append(
            evaluate_ranking(
                query_id=gold_query.query_id,
                retrieved_chunk_ids=[
                    result.chunk.chunk_id
                    for result in hybrid_results
                ],
                relevant_chunk_ids=(
                    gold_query.relevant_chunk_ids
                ),
            )
        )

    summaries = [
        summarise_metrics(
            "dense",
            dense_metrics,
        ),
        summarise_metrics(
            "bm25",
            sparse_metrics,
        ),
        summarise_metrics(
            "hybrid",
            hybrid_metrics,
        ),
    ]

    output_directory = (
        settings.project_root
        / "evaluation"
        / "results"
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    json_path = (
        output_directory
        / "northstar_retrieval_comparison.json"
    )

    json_path.write_text(
        json.dumps(
            {
                "dataset_id": (
                    gold_dataset.dataset_id
                ),
                "summaries": [
                    summary.model_dump(
                        mode="json"
                    )
                    for summary in summaries
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    csv_path = (
        output_directory
        / "northstar_retrieval_comparison.csv"
    )

    with csv_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "retriever",
                "query_count",
                "mrr",
                "recall_at_1",
                "recall_at_3",
                "recall_at_5",
                "success_at_1",
                "success_at_3",
                "success_at_5",
            ],
        )

        writer.writeheader()

        for summary in summaries:
            writer.writerow(
                {
                    "retriever": (
                        summary.retriever_name
                    ),
                    "query_count": (
                        summary.query_count
                    ),
                    "mrr": (
                        summary.mean_reciprocal_rank
                    ),
                    "recall_at_1": (
                        summary.mean_recall_at_1
                    ),
                    "recall_at_3": (
                        summary.mean_recall_at_3
                    ),
                    "recall_at_5": (
                        summary.mean_recall_at_5
                    ),
                    "success_at_1": (
                        summary.success_rate_at_1
                    ),
                    "success_at_3": (
                        summary.success_rate_at_3
                    ),
                    "success_at_5": (
                        summary.success_rate_at_5
                    ),
                }
            )

    print("Retrieval evaluation completed.")
    print()

    for summary in summaries:
        print_summary(summary)

    print()
    print(f"JSON: {json_path}")
    print(f"CSV: {csv_path}")


if __name__ == "__main__":
    main()
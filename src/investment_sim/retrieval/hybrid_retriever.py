from __future__ import annotations

from dataclasses import dataclass

from investment_sim.schemas import (
    DenseSearchResult,
    EvidenceChunk,
    HybridSearchResult,
    SparseSearchResult,
)


@dataclass
class _FusionRecord:
    """Mutable intermediate record used during rank fusion."""

    chunk: EvidenceChunk
    fusion_score: float = 0.0

    dense_rank: int | None = None
    sparse_rank: int | None = None

    dense_score: float | None = None
    sparse_score: float | None = None


def reciprocal_rank_fusion(
    dense_results: list[
        DenseSearchResult
    ],
    sparse_results: list[
        SparseSearchResult
    ],
    top_k: int = 5,
    rank_constant: int = 60,
    dense_weight: float = 1.0,
    sparse_weight: float = 1.0,
) -> list[HybridSearchResult]:
    """
    Fuse dense and sparse rankings with weighted RRF.

    RRF uses rank positions rather than attempting to directly compare
    cosine similarity with BM25 scores, which have different scales.
    """

    if top_k < 1:
        raise ValueError(
            "top_k must be positive."
        )

    if rank_constant < 1:
        raise ValueError(
            "rank_constant must be positive."
        )

    if dense_weight < 0 or sparse_weight < 0:
        raise ValueError(
            "Fusion weights cannot be negative."
        )

    if dense_weight == 0 and sparse_weight == 0:
        raise ValueError(
            "At least one fusion weight must be positive."
        )

    records: dict[
        str,
        _FusionRecord,
    ] = {}

    for result in dense_results:
        chunk_id = result.chunk.chunk_id

        record = records.setdefault(
            chunk_id,
            _FusionRecord(
                chunk=result.chunk
            ),
        )

        record.dense_rank = result.rank
        record.dense_score = result.score
        record.fusion_score += (
            dense_weight
            / (
                rank_constant
                + result.rank
            )
        )

    for result in sparse_results:
        chunk_id = result.chunk.chunk_id

        record = records.setdefault(
            chunk_id,
            _FusionRecord(
                chunk=result.chunk
            ),
        )

        record.sparse_rank = result.rank
        record.sparse_score = result.score
        record.fusion_score += (
            sparse_weight
            / (
                rank_constant
                + result.rank
            )
        )

    ranked_records = sorted(
        records.values(),
        key=lambda record: (
            -record.fusion_score,
            record.chunk.chunk_id,
        ),
    )

    return [
        HybridSearchResult(
            rank=rank,
            fusion_score=record.fusion_score,
            dense_rank=record.dense_rank,
            sparse_rank=record.sparse_rank,
            dense_score=record.dense_score,
            sparse_score=record.sparse_score,
            chunk=record.chunk,
        )
        for rank, record in enumerate(
            ranked_records[:top_k],
            start=1,
        )
    ]
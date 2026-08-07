from __future__ import annotations

from collections.abc import Sequence
from statistics import mean

from investment_sim.schemas import (
    RetrievalEvaluationSummary,
    RetrievalQueryMetrics,
)


class RetrievalEvaluationError(RuntimeError):
    """Raised when a retrieval ranking cannot be evaluated."""


def first_relevant_rank(
    retrieved_chunk_ids: Sequence[str],
    relevant_chunk_ids: set[str],
) -> int | None:
    """Return the one-indexed rank of the first relevant result."""

    for rank, chunk_id in enumerate(
        retrieved_chunk_ids,
        start=1,
    ):
        if chunk_id in relevant_chunk_ids:
            return rank

    return None


def recall_at_k(
    retrieved_chunk_ids: Sequence[str],
    relevant_chunk_ids: set[str],
    k: int,
) -> float:
    """Return the proportion of relevant chunks found in the top k."""

    if k < 1:
        raise ValueError(
            "Metric cutoff k must be positive."
        )

    if not relevant_chunk_ids:
        raise RetrievalEvaluationError(
            "At least one relevant chunk is required."
        )

    retrieved_at_k = set(
        retrieved_chunk_ids[:k]
    )

    retrieved_relevant = (
        retrieved_at_k
        & relevant_chunk_ids
    )

    return (
        len(retrieved_relevant)
        / len(relevant_chunk_ids)
    )


def success_at_k(
    retrieved_chunk_ids: Sequence[str],
    relevant_chunk_ids: set[str],
    k: int,
) -> float:
    """Return one when any relevant chunk appears in the top k."""

    if k < 1:
        raise ValueError(
            "Metric cutoff k must be positive."
        )

    retrieved_at_k = set(
        retrieved_chunk_ids[:k]
    )

    return float(
        bool(
            retrieved_at_k
            & relevant_chunk_ids
        )
    )


def reciprocal_rank(
    retrieved_chunk_ids: Sequence[str],
    relevant_chunk_ids: set[str],
) -> float:
    """Return the reciprocal rank of the first relevant result."""

    rank = first_relevant_rank(
        retrieved_chunk_ids,
        relevant_chunk_ids,
    )

    if rank is None:
        return 0.0

    return 1.0 / rank


def evaluate_ranking(
    query_id: str,
    retrieved_chunk_ids: Sequence[str],
    relevant_chunk_ids: Sequence[str],
) -> RetrievalQueryMetrics:
    """Calculate retrieval metrics for one question."""

    relevant_set = set(
        relevant_chunk_ids
    )

    if not relevant_set:
        raise RetrievalEvaluationError(
            f"Query {query_id} has no relevant chunk labels."
        )

    retrieved_list = list(
        retrieved_chunk_ids
    )

    return RetrievalQueryMetrics(
        query_id=query_id,
        retrieved_chunk_ids=retrieved_list,
        first_relevant_rank=first_relevant_rank(
            retrieved_list,
            relevant_set,
        ),
        reciprocal_rank=reciprocal_rank(
            retrieved_list,
            relevant_set,
        ),
        recall_at_1=recall_at_k(
            retrieved_list,
            relevant_set,
            1,
        ),
        recall_at_3=recall_at_k(
            retrieved_list,
            relevant_set,
            3,
        ),
        recall_at_5=recall_at_k(
            retrieved_list,
            relevant_set,
            5,
        ),
        success_at_1=success_at_k(
            retrieved_list,
            relevant_set,
            1,
        ),
        success_at_3=success_at_k(
            retrieved_list,
            relevant_set,
            3,
        ),
        success_at_5=success_at_k(
            retrieved_list,
            relevant_set,
            5,
        ),
    )


def summarise_metrics(
    retriever_name: str,
    query_metrics: Sequence[
        RetrievalQueryMetrics
    ],
) -> RetrievalEvaluationSummary:
    """Aggregate metrics across retrieval questions."""

    metrics = list(
        query_metrics
    )

    if not metrics:
        raise RetrievalEvaluationError(
            "At least one evaluated query is required."
        )

    return RetrievalEvaluationSummary(
        retriever_name=retriever_name,
        query_count=len(metrics),
        mean_reciprocal_rank=mean(
            metric.reciprocal_rank
            for metric in metrics
        ),
        mean_recall_at_1=mean(
            metric.recall_at_1
            for metric in metrics
        ),
        mean_recall_at_3=mean(
            metric.recall_at_3
            for metric in metrics
        ),
        mean_recall_at_5=mean(
            metric.recall_at_5
            for metric in metrics
        ),
        success_rate_at_1=mean(
            metric.success_at_1
            for metric in metrics
        ),
        success_rate_at_3=mean(
            metric.success_at_3
            for metric in metrics
        ),
        success_rate_at_5=mean(
            metric.success_at_5
            for metric in metrics
        ),
        query_metrics=metrics,
    )
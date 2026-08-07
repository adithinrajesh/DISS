import pytest

from investment_sim.evaluation.retrieval_metrics import (
    RetrievalEvaluationError,
    evaluate_ranking,
    first_relevant_rank,
    recall_at_k,
    reciprocal_rank,
    summarise_metrics,
)


def test_first_relevant_rank_is_one_indexed() -> None:
    rank = first_relevant_rank(
        retrieved_chunk_ids=[
            "irrelevant",
            "relevant",
            "another",
        ],
        relevant_chunk_ids={"relevant"},
    )

    assert rank == 2


def test_recall_at_k_supports_multiple_relevant_chunks() -> None:
    recall = recall_at_k(
        retrieved_chunk_ids=[
            "relevant_a",
            "irrelevant",
            "relevant_b",
        ],
        relevant_chunk_ids={
            "relevant_a",
            "relevant_b",
        },
        k=3,
    )

    assert recall == pytest.approx(1.0)


def test_reciprocal_rank_is_zero_when_no_hit() -> None:
    score = reciprocal_rank(
        retrieved_chunk_ids=[
            "chunk_a",
            "chunk_b",
        ],
        relevant_chunk_ids={
            "chunk_c",
        },
    )

    assert score == 0.0


def test_evaluate_ranking_calculates_cutoffs() -> None:
    metrics = evaluate_ranking(
        query_id="test_query",
        retrieved_chunk_ids=[
            "irrelevant",
            "relevant_a",
            "irrelevant_2",
            "relevant_b",
            "irrelevant_3",
        ],
        relevant_chunk_ids=[
            "relevant_a",
            "relevant_b",
        ],
    )

    assert metrics.first_relevant_rank == 2
    assert metrics.reciprocal_rank == pytest.approx(
        0.5
    )

    assert metrics.recall_at_1 == 0.0
    assert metrics.recall_at_3 == pytest.approx(
        0.5
    )
    assert metrics.recall_at_5 == pytest.approx(
        1.0
    )

    assert metrics.success_at_1 == 0.0
    assert metrics.success_at_3 == 1.0


def test_summary_averages_query_metrics() -> None:
    first = evaluate_ranking(
        query_id="first",
        retrieved_chunk_ids=[
            "relevant_a",
        ],
        relevant_chunk_ids=[
            "relevant_a",
        ],
    )

    second = evaluate_ranking(
        query_id="second",
        retrieved_chunk_ids=[
            "irrelevant",
            "relevant_b",
        ],
        relevant_chunk_ids=[
            "relevant_b",
        ],
    )

    summary = summarise_metrics(
        retriever_name="test",
        query_metrics=[
            first,
            second,
        ],
    )

    assert summary.query_count == 2
    assert summary.mean_reciprocal_rank == pytest.approx(
        0.75
    )
    assert summary.success_rate_at_1 == pytest.approx(
        0.5
    )


def test_query_without_gold_labels_is_rejected() -> None:
    with pytest.raises(
        RetrievalEvaluationError,
        match="no relevant chunk",
    ):
        evaluate_ranking(
            query_id="unlabelled",
            retrieved_chunk_ids=[
                "chunk_a",
            ],
            relevant_chunk_ids=[],
        )
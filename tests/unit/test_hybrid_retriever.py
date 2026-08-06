from investment_sim.retrieval.hybrid_retriever import (
    reciprocal_rank_fusion,
)
from investment_sim.schemas import (
    DenseSearchResult,
    EvidenceChunk,
    SparseSearchResult,
)

SOURCE_SHA256 = "a" * 64


def build_chunk(
    index: int,
) -> EvidenceChunk:
    text = (
        f"Evidence chunk {index} contains financial "
        "information for hybrid retrieval testing."
    )

    words = text.split()

    return EvidenceChunk(
        chunk_id=f"document.item_7.chunk_{index:04d}",
        case_id="test_case",
        document_id="document",
        section_id="document.item_7",
        item_code="7",
        section_title="Item 7 Management Discussion",
        chunk_index=index,
        text=text,
        word_start=index * 100,
        word_end=(
            index * 100
            + len(words)
        ),
        word_count=len(words),
        source_sha256=SOURCE_SHA256,
        source_anchor=f"anchor_{index}",
    )


def test_chunk_in_both_lists_ranks_first() -> None:
    first = build_chunk(0)
    shared = build_chunk(1)
    third = build_chunk(2)

    dense_results = [
        DenseSearchResult(
            rank=1,
            score=0.90,
            chunk=first,
        ),
        DenseSearchResult(
            rank=2,
            score=0.85,
            chunk=shared,
        ),
    ]

    sparse_results = [
        SparseSearchResult(
            rank=1,
            score=8.0,
            chunk=shared,
        ),
        SparseSearchResult(
            rank=2,
            score=6.0,
            chunk=third,
        ),
    ]

    results = reciprocal_rank_fusion(
        dense_results=dense_results,
        sparse_results=sparse_results,
        top_k=3,
    )

    assert results[0].chunk == shared
    assert results[0].dense_rank == 2
    assert results[0].sparse_rank == 1


def test_fusion_retains_single_retriever_results() -> None:
    dense_only = build_chunk(0)
    sparse_only = build_chunk(1)

    results = reciprocal_rank_fusion(
        dense_results=[
            DenseSearchResult(
                rank=1,
                score=0.8,
                chunk=dense_only,
            )
        ],
        sparse_results=[
            SparseSearchResult(
                rank=1,
                score=4.0,
                chunk=sparse_only,
            )
        ],
        top_k=2,
    )

    assert {
        result.chunk.chunk_id
        for result in results
    } == {
        dense_only.chunk_id,
        sparse_only.chunk_id,
    }
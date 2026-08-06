import pytest

from investment_sim.retrieval.bm25_index import (
    BM25Index,
)
from investment_sim.schemas import EvidenceChunk

SOURCE_SHA256 = "a" * 64


def build_chunk(
    index: int,
    text: str,
    item_code: str = "7",
) -> EvidenceChunk:
    words = text.split()

    return EvidenceChunk(
        chunk_id=f"document.item_{item_code}.chunk_{index:04d}",
        case_id="test_case",
        document_id="document",
        section_id=f"document.item_{item_code}",
        item_code=item_code,
        section_title=f"Item {item_code} Test",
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


def test_exact_financial_terms_rank_highly() -> None:
    chunks = [
        build_chunk(
            0,
            (
                "Capital expenditures increased as the company "
                "expanded cloud and artificial intelligence capacity."
            ),
        ),
        build_chunk(
            1,
            (
                "Foreign currency movements affected international "
                "revenue and expenses."
            ),
        ),
        build_chunk(
            2,
            (
                "Free cash flow declined because capital expenditures "
                "increased during the financial year."
            ),
        ),
    ]

    index = BM25Index(chunks)

    results = index.search(
        query="free cash flow capital expenditures",
        top_k=3,
    )

    assert results[0].chunk == chunks[2]
    assert results[0].score > results[1].score


def test_unknown_query_returns_no_results() -> None:
    chunks = [
        build_chunk(
            0,
            "Revenue increased during the year.",
        )
    ]

    index = BM25Index(chunks)

    results = index.search(
        query="unicorn zebrafish",
    )

    assert results == []


def test_item_filter_is_applied() -> None:
    chunks = [
        build_chunk(
            0,
            "Capital expenditures increased.",
            item_code="7",
        ),
        build_chunk(
            1,
            "Capital expenditure risk may affect returns.",
            item_code="1A",
        ),
    ]

    index = BM25Index(chunks)

    results = index.search(
        query="capital expenditure",
        item_codes={"1A"},
    )

    assert len(results) == 1
    assert results[0].chunk.item_code == "1A"


def test_invalid_b_parameter_is_rejected() -> None:
    chunks = [
        build_chunk(
            0,
            "Financial evidence for testing.",
        )
    ]

    with pytest.raises(
        ValueError,
        match="between zero and one",
    ):
        BM25Index(
            chunks,
            b=1.5,
        )
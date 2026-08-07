from investment_sim.llm.evidence_context import (
    build_evidence_context,
)
from investment_sim.schemas import (
    EvidenceChunk,
    HybridSearchResult,
)

SOURCE_SHA256 = "a" * 64


def build_result() -> HybridSearchResult:
    text = (
        "Cloud and AI infrastructure investment "
        "may increase operating costs and reduce "
        "operating margins."
    )

    words = text.split()

    chunk = EvidenceChunk(
        chunk_id=(
            "document.item_7.chunk_0001"
        ),
        case_id="test_case",
        document_id="document",
        section_id="document.item_7",
        item_code="7",
        section_title=(
            "Management Discussion"
        ),
        chunk_index=1,
        text=text,
        word_start=100,
        word_end=(
            100
            + len(words)
        ),
        word_count=len(words),
        source_sha256=SOURCE_SHA256,
        source_anchor="anchor_1",
    )

    return HybridSearchResult(
        rank=1,
        fusion_score=0.03,
        dense_rank=1,
        sparse_rank=2,
        dense_score=0.8,
        sparse_score=5.0,
        chunk=chunk,
    )


def test_context_preserves_evidence_id() -> None:
    context = build_evidence_context(
        [build_result()]
    )

    assert (
        "EVIDENCE_ID: "
        "document.item_7.chunk_0001"
        in context
    )

    assert "SEC_ITEM: 7" in context

    assert (
        "increase operating costs"
        in context
    )


def test_context_truncates_large_chunks() -> None:
    result = build_result()

    result.chunk.text = (
        "financial evidence " * 1_000
    )

    context = build_evidence_context(
        [result],
        maximum_characters_per_chunk=500,
    )

    assert len(context) < 1_000
    assert "..." in context
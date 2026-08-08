import numpy as np

from investment_sim.retrieval.bm25_index import (
    BM25Index,
)
from investment_sim.retrieval.dense_index import (
    DenseIndex,
)
from investment_sim.retrieval.hybrid_service import (
    HybridEvidenceRetriever,
)
from investment_sim.schemas import (
    EvidenceChunk,
)

SOURCE_SHA256 = "a" * 64


class FakeEmbedder:
    def encode_query(
        self,
        query: str,
    ) -> np.ndarray:
        del query

        return np.asarray(
            [1.0, 0.0],
            dtype=np.float32,
        )


def build_chunk(
    index: int,
    text: str,
) -> EvidenceChunk:
    words = text.split()

    return EvidenceChunk(
        chunk_id=(
            f"document.item_7."
            f"chunk_{index:04d}"
        ),
        case_id="test_case",
        document_id="document",
        section_id="document.item_7",
        item_code="7",
        section_title="Management Discussion",
        chunk_index=index,
        text=text,
        word_start=index * 100,
        word_end=(
            index * 100
            + len(words)
        ),
        word_count=len(words),
        source_sha256=SOURCE_SHA256,
        source_anchor=(
            f"anchor_{index}"
        ),
    )


def test_hybrid_service_returns_results() -> None:
    chunks = [
        build_chunk(
            0,
            (
                "Capital expenditure increased "
                "for cloud infrastructure."
            ),
        ),
        build_chunk(
            1,
            (
                "Foreign currency changes affected "
                "international operations."
            ),
        ),
    ]

    embeddings = np.asarray(
        [
            [1.0, 0.0],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )

    service = HybridEvidenceRetriever(
        dense_index=DenseIndex(
            chunks=chunks,
            embeddings=embeddings,
        ),
        sparse_index=BM25Index(
            chunks=chunks
        ),
        embedder=FakeEmbedder(),
        candidate_k=2,
        top_k=2,
    )

    results = service.search(
        "capital expenditure cloud"
    )

    assert results
    assert results[0].chunk == chunks[0]
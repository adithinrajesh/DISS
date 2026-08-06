import numpy as np
import pytest

from investment_sim.retrieval.dense_index import (
    DenseIndex,
    DenseIndexError,
)
from investment_sim.schemas import EvidenceChunk

SOURCE_SHA256 = "a" * 64


class FakeQueryEmbedder:
    """Deterministic query embedder for unit tests."""

    def __init__(
        self,
        query_vector: list[float],
    ) -> None:
        self.query_vector = np.asarray(
            query_vector,
            dtype=np.float32,
        )

    def encode_query(
        self,
        query: str,
    ) -> np.ndarray:
        del query
        return self.query_vector


def build_chunk(
    index: int,
    item_code: str,
) -> EvidenceChunk:
    text = (
        f"Evidence chunk {index} contains enough "
        "financial information for retrieval testing."
    )

    return EvidenceChunk(
        chunk_id=f"document.item_{item_code}.chunk_{index:04d}",
        case_id="test_case",
        document_id="document",
        section_id=f"document.item_{item_code}",
        item_code=item_code,
        section_title=f"Item {item_code} Test Section",
        chunk_index=index,
        text=text,
        word_start=index * 10,
        word_end=(index * 10) + 10,
        word_count=10,
        source_sha256=SOURCE_SHA256,
        source_anchor=f"anchor_{index}",
    )


def test_dense_search_returns_cosine_ranking() -> None:
    chunks = [
        build_chunk(0, "1"),
        build_chunk(1, "1A"),
        build_chunk(2, "7"),
    ]

    embeddings = np.asarray(
        [
            [1.0, 0.0],
            [0.8, 0.6],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )

    index = DenseIndex(
        chunks=chunks,
        embeddings=embeddings,
    )

    results = index.search(
        query="capital investment",
        embedder=FakeQueryEmbedder(
            [1.0, 0.0]
        ),
        top_k=3,
    )

    assert [
        result.chunk.chunk_id
        for result in results
    ] == [
        chunks[0].chunk_id,
        chunks[1].chunk_id,
        chunks[2].chunk_id,
    ]

    assert results[0].score == pytest.approx(
        1.0
    )
    assert results[1].score == pytest.approx(
        0.8
    )


def test_dense_search_supports_item_filter() -> None:
    chunks = [
        build_chunk(0, "1"),
        build_chunk(1, "1A"),
        build_chunk(2, "7"),
    ]

    embeddings = np.asarray(
        [
            [1.0, 0.0],
            [0.8, 0.6],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )

    index = DenseIndex(
        chunks=chunks,
        embeddings=embeddings,
    )

    results = index.search(
        query="risk",
        embedder=FakeQueryEmbedder(
            [1.0, 0.0]
        ),
        top_k=5,
        item_codes={"1A"},
    )

    assert len(results) == 1
    assert results[0].chunk.item_code == "1A"


def test_embedding_count_must_match_chunks() -> None:
    chunks = [
        build_chunk(0, "1"),
        build_chunk(1, "1A"),
    ]

    embeddings = np.asarray(
        [[1.0, 0.0]],
        dtype=np.float32,
    )

    with pytest.raises(
        DenseIndexError,
        match="row count",
    ):
        DenseIndex(
            chunks=chunks,
            embeddings=embeddings,
        )


def test_embeddings_must_be_normalised() -> None:
    chunks = [
        build_chunk(0, "1"),
    ]

    embeddings = np.asarray(
        [[4.0, 0.0]],
        dtype=np.float32,
    )

    with pytest.raises(
        DenseIndexError,
        match="normalised",
    ):
        DenseIndex(
            chunks=chunks,
            embeddings=embeddings,
        )
from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np

from investment_sim.schemas import (
    DenseSearchResult,
    EvidenceChunk,
)


class QueryEmbedder(Protocol):
    """Interface required by the dense search index."""

    def encode_query(
        self,
        query: str,
    ) -> np.ndarray:
        """Encode one search query."""


class DenseIndexError(RuntimeError):
    """Raised when a dense index is invalid."""


class DenseIndex:
    """Exact cosine search over normalised chunk embeddings."""

    def __init__(
        self,
        chunks: Sequence[EvidenceChunk],
        embeddings: np.ndarray,
    ) -> None:
        if not chunks:
            raise DenseIndexError(
                "A dense index requires at least one chunk."
            )

        matrix = np.asarray(
            embeddings,
            dtype=np.float32,
        )

        if matrix.ndim != 2:
            raise DenseIndexError(
                "Embedding matrix must have two dimensions."
            )

        if matrix.shape[0] != len(chunks):
            raise DenseIndexError(
                "Embedding row count must match chunk count."
            )

        if matrix.shape[1] < 1:
            raise DenseIndexError(
                "Embeddings must have at least one dimension."
            )

        if not np.isfinite(matrix).all():
            raise DenseIndexError(
                "Embedding matrix contains non-finite values."
            )

        norms = np.linalg.norm(
            matrix,
            axis=1,
        )

        if not np.allclose(
            norms,
            1.0,
            atol=1e-3,
        ):
            raise DenseIndexError(
                "Document embeddings must be normalised."
            )

        self.chunks = list(chunks)
        self.embeddings = matrix

    @property
    def embedding_dimension(self) -> int:
        """Return the vector dimension."""

        return int(
            self.embeddings.shape[1]
        )

    def search(
        self,
        query: str,
        embedder: QueryEmbedder,
        top_k: int = 5,
        item_codes: set[str] | None = None,
    ) -> list[DenseSearchResult]:
        """Return the highest-scoring chunks for a query."""

        if top_k < 1:
            raise ValueError(
                "top_k must be positive."
            )

        query_embedding = np.asarray(
            embedder.encode_query(query),
            dtype=np.float32,
        )

        if query_embedding.ndim != 1:
            raise DenseIndexError(
                "Query embedding must be one-dimensional."
            )

        if (
            query_embedding.shape[0]
            != self.embedding_dimension
        ):
            raise DenseIndexError(
                "Query and document embedding dimensions differ."
            )

        query_norm = np.linalg.norm(
            query_embedding
        )

        if not np.isclose(
            query_norm,
            1.0,
            atol=1e-3,
        ):
            raise DenseIndexError(
                "Query embedding must be normalised."
            )

        candidate_indices = [
            index
            for index, chunk in enumerate(
                self.chunks
            )
            if (
                item_codes is None
                or chunk.item_code in item_codes
            )
        ]

        if not candidate_indices:
            return []

        candidate_matrix = self.embeddings[
            candidate_indices
        ]

        scores = (
            candidate_matrix
            @ query_embedding
        )

        ranked_local_indices = np.argsort(
            -scores,
            kind="stable",
        )[:top_k]

        results: list[
            DenseSearchResult
        ] = []

        for rank, local_index in enumerate(
            ranked_local_indices,
            start=1,
        ):
            original_index = candidate_indices[
                int(local_index)
            ]

            results.append(
                DenseSearchResult(
                    rank=rank,
                    score=float(
                        scores[local_index]
                    ),
                    chunk=self.chunks[
                        original_index
                    ],
                )
            )

        return results
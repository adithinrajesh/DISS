from __future__ import annotations

from investment_sim.retrieval.bm25_index import (
    BM25Index,
)
from investment_sim.retrieval.dense_index import (
    DenseIndex,
    QueryEmbedder,
)
from investment_sim.retrieval.hybrid_retriever import (
    reciprocal_rank_fusion,
)
from investment_sim.schemas import (
    HybridSearchResult,
)


class HybridEvidenceRetriever:
    """Reusable dense + BM25 + RRF evidence retriever."""

    def __init__(
        self,
        *,
        dense_index: DenseIndex,
        sparse_index: BM25Index,
        embedder: QueryEmbedder,
        candidate_k: int = 20,
        top_k: int = 5,
    ) -> None:
        if candidate_k < top_k:
            raise ValueError(
                "candidate_k must be at least top_k."
            )

        if top_k < 1:
            raise ValueError(
                "top_k must be positive."
            )

        self.dense_index = dense_index
        self.sparse_index = sparse_index
        self.embedder = embedder
        self.candidate_k = candidate_k
        self.top_k = top_k

    def search(
        self,
        query: str,
    ) -> list[HybridSearchResult]:
        """Retrieve fused financial evidence."""

        cleaned_query = query.strip()

        if not cleaned_query:
            raise ValueError(
                "Retrieval query cannot be empty."
            )

        dense_results = (
            self.dense_index.search(
                query=cleaned_query,
                embedder=self.embedder,
                top_k=self.candidate_k,
            )
        )

        sparse_results = (
            self.sparse_index.search(
                query=cleaned_query,
                top_k=self.candidate_k,
            )
        )

        return reciprocal_rank_fusion(
            dense_results=dense_results,
            sparse_results=sparse_results,
            top_k=self.top_k,
        )
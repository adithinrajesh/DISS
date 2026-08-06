from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Sequence

from investment_sim.retrieval.tokenizer import (
    tokenize_financial_text,
)
from investment_sim.schemas import (
    EvidenceChunk,
    SparseSearchResult,
)


class BM25IndexError(RuntimeError):
    """Raised when a BM25 index cannot be constructed safely."""


class BM25Index:
    """Transparent BM25 lexical retrieval over evidence chunks."""

    def __init__(
        self,
        chunks: Sequence[EvidenceChunk],
        tokenizer: Callable[
            [str],
            list[str],
        ] = tokenize_financial_text,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if not chunks:
            raise BM25IndexError(
                "A BM25 index requires at least one chunk."
            )

        if k1 <= 0:
            raise ValueError(
                "BM25 k1 must be positive."
            )

        if not 0 <= b <= 1:
            raise ValueError(
                "BM25 b must be between zero and one."
            )

        self.chunks = list(chunks)
        self.tokenizer = tokenizer
        self.k1 = k1
        self.b = b

        self.document_tokens = [
            tokenizer(chunk.text)
            for chunk in self.chunks
        ]

        if any(
            not tokens
            for tokens in self.document_tokens
        ):
            raise BM25IndexError(
                "Every indexed chunk must contain tokens."
            )

        self.document_lengths = [
            len(tokens)
            for tokens in self.document_tokens
        ]

        self.average_document_length = (
            sum(self.document_lengths)
            / len(self.document_lengths)
        )

        self.term_frequencies = [
            Counter(tokens)
            for tokens in self.document_tokens
        ]

        document_frequencies: Counter[str] = Counter()

        for tokens in self.document_tokens:
            document_frequencies.update(
                set(tokens)
            )

        document_count = len(
            self.document_tokens
        )

        self.inverse_document_frequencies = {
            term: math.log(
                1
                + (
                    (
                        document_count
                        - frequency
                        + 0.5
                    )
                    / (
                        frequency
                        + 0.5
                    )
                )
            )
            for term, frequency
            in document_frequencies.items()
        }

    def _score_document(
        self,
        query_terms: set[str],
        document_index: int,
    ) -> float:
        """Calculate one BM25 document score."""

        score = 0.0

        term_frequency = self.term_frequencies[
            document_index
        ]
        document_length = self.document_lengths[
            document_index
        ]

        length_normalisation = (
            1
            - self.b
            + self.b
            * (
                document_length
                / self.average_document_length
            )
        )

        for term in query_terms:
            frequency = term_frequency.get(
                term,
                0,
            )

            if frequency == 0:
                continue

            inverse_document_frequency = (
                self.inverse_document_frequencies[
                    term
                ]
            )

            numerator = (
                frequency
                * (
                    self.k1
                    + 1
                )
            )

            denominator = (
                frequency
                + self.k1
                * length_normalisation
            )

            score += (
                inverse_document_frequency
                * numerator
                / denominator
            )

        return score

    def search(
        self,
        query: str,
        top_k: int = 5,
        item_codes: set[str] | None = None,
    ) -> list[SparseSearchResult]:
        """Return the highest-scoring lexical matches."""

        if top_k < 1:
            raise ValueError(
                "top_k must be positive."
            )

        query_terms = set(
            self.tokenizer(query)
        )

        if not query_terms:
            return []

        scored_candidates: list[
            tuple[int, float]
        ] = []

        for index, chunk in enumerate(
            self.chunks
        ):
            if (
                item_codes is not None
                and chunk.item_code
                not in item_codes
            ):
                continue

            score = self._score_document(
                query_terms=query_terms,
                document_index=index,
            )

            if score > 0:
                scored_candidates.append(
                    (
                        index,
                        score,
                    )
                )

        scored_candidates.sort(
            key=lambda record: (
                -record[1],
                record[0],
            )
        )

        results: list[
            SparseSearchResult
        ] = []

        for rank, (
            chunk_index,
            score,
        ) in enumerate(
            scored_candidates[:top_k],
            start=1,
        ):
            results.append(
                SparseSearchResult(
                    rank=rank,
                    score=score,
                    chunk=self.chunks[
                        chunk_index
                    ],
                )
            )

        return results
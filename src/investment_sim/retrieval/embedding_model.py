from __future__ import annotations

from collections.abc import Sequence
from importlib.metadata import version

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

BGE_QUERY_INSTRUCTION = (
    "Represent this sentence for searching relevant passages: "
)


class EmbeddingModelError(RuntimeError):
    """Raised when text embeddings cannot be generated safely."""


class SentenceTransformerEmbedder:
    """GPU-aware Sentence Transformers embedding wrapper."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        device: str | None = None,
        batch_size: int = 32,
    ) -> None:
        if batch_size < 1:
            raise ValueError(
                "Embedding batch size must be positive."
            )

        self.model_name = model_name
        self.batch_size = batch_size

        self.device = device or (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        self.model = SentenceTransformer(
            model_name,
            device=self.device,
        )

        dimension = (
            self.model.get_embedding_dimension()
        )

        if dimension is None:
            raise EmbeddingModelError(
                "The embedding model did not report "
                "an embedding dimension."
            )

        self.embedding_dimension = int(
            dimension
        )
        self.maximum_sequence_length = int(
            self.model.max_seq_length
        )

        self.query_instruction = (
            BGE_QUERY_INSTRUCTION
        )

        self.torch_version = torch.__version__
        self.sentence_transformers_version = version(
            "sentence-transformers"
        )

        self.model_revision = (
            self._discover_model_revision()
        )

    def _discover_model_revision(
        self,
    ) -> str | None:
        """Read the downloaded model revision when available."""

        try:
            transformer_module = self.model[0]
            auto_model = transformer_module.auto_model
            revision = getattr(
                auto_model.config,
                "_commit_hash",
                None,
            )
        except (AttributeError, IndexError):
            return None

        if revision is None:
            return None

        return str(revision)

    def token_lengths(
        self,
        texts: Sequence[str],
    ) -> list[int]:
        """Return untruncated tokenizer lengths."""

        encoded = self.model.tokenizer(
            list(texts),
            add_special_tokens=True,
            padding=False,
            truncation=False,
        )

        input_ids = encoded["input_ids"]

        return [
            len(token_ids)
            for token_ids in input_ids
        ]

    def encode_documents(
        self,
        texts: Sequence[str],
        show_progress: bool = True,
    ) -> np.ndarray:
        """Encode passages without a query instruction."""

        if not texts:
            raise EmbeddingModelError(
                "At least one document is required."
            )

        embeddings = self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            device=self.device,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=show_progress,
        )

        return np.asarray(
            embeddings,
            dtype=np.float32,
        )

    def encode_query(
        self,
        query: str,
    ) -> np.ndarray:
        """Encode one retrieval query with the BGE instruction."""

        cleaned_query = query.strip()

        if not cleaned_query:
            raise EmbeddingModelError(
                "The retrieval query cannot be empty."
            )

        instructed_query = (
            f"{self.query_instruction}"
            f"{cleaned_query}"
        )

        embedding = self.model.encode(
            [instructed_query],
            batch_size=1,
            device=self.device,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        return np.asarray(
            embedding[0],
            dtype=np.float32,
        )
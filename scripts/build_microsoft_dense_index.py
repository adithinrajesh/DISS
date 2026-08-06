from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from investment_sim.config import Settings
from investment_sim.data.filing_downloader import (
    calculate_sha256,
)
from investment_sim.retrieval.dense_index import (
    DenseIndex,
)
from investment_sim.retrieval.embedding_model import (
    DEFAULT_EMBEDDING_MODEL,
    SentenceTransformerEmbedder,
)
from investment_sim.schemas import (
    ChunkCollection,
    DenseIndexManifest,
)

CASE_ID = "northstar_technology_fy2025"
DOCUMENT_ID = (
    "northstar_technology_fy2025."
    "10k.0000950170-25-100235"
)


def load_chunk_collection(
    path: Path,
) -> ChunkCollection:
    """Load and validate a processed chunk collection."""

    payload = json.loads(
        path.read_text(encoding="utf-8")
    )

    return ChunkCollection.model_validate(
        payload
    )


def relative_path(
    path: Path,
    project_root: Path,
) -> str:
    """Return a portable path relative to the project."""

    return path.resolve().relative_to(
        project_root.resolve()
    ).as_posix()


def main() -> None:
    settings = Settings.from_environment()

    chunks_path = (
        settings.processed_data_directory
        / "chunks"
        / CASE_ID
        / f"{DOCUMENT_ID}.prose_chunks.json"
    )

    collection = load_chunk_collection(
        chunks_path
    )

    embedder = SentenceTransformerEmbedder(
        model_name=DEFAULT_EMBEDDING_MODEL,
        batch_size=32,
    )

    texts = [
        chunk.text
        for chunk in collection.chunks
    ]

    token_lengths = embedder.token_lengths(
        texts
    )

    overlength_chunks = [
        (
            chunk.chunk_id,
            token_length,
        )
        for chunk, token_length
        in zip(
            collection.chunks,
            token_lengths,
            strict=True,
        )
        if token_length
        > embedder.maximum_sequence_length
    ]

    if overlength_chunks:
        examples = ", ".join(
            (
                f"{chunk_id}: "
                f"{token_length} tokens"
            )
            for chunk_id, token_length
            in overlength_chunks[:5]
        )

        raise RuntimeError(
            f"{len(overlength_chunks)} chunks exceed "
            f"the model limit of "
            f"{embedder.maximum_sequence_length} tokens. "
            f"Examples: {examples}"
        )

    embeddings = embedder.encode_documents(
        texts
    )

    dense_index = DenseIndex(
        chunks=collection.chunks,
        embeddings=embeddings,
    )

    output_directory = (
        settings.processed_data_directory
        / "indexes"
        / CASE_ID
    )
    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    embeddings_path = (
        output_directory
        / f"{DOCUMENT_ID}.bge_small.npy"
    )

    np.save(
        embeddings_path,
        dense_index.embeddings,
        allow_pickle=False,
    )

    embeddings_checksum = calculate_sha256(
        embeddings_path
    )

    manifest = DenseIndexManifest(
        case_id=CASE_ID,
        document_id=DOCUMENT_ID,
        source_sha256=collection.source_sha256,
        model_name=embedder.model_name,
        model_revision=embedder.model_revision,
        query_instruction=(
            embedder.query_instruction
        ),
        embedding_dimension=(
            dense_index.embedding_dimension
        ),
        chunk_count=len(
            collection.chunks
        ),
        maximum_token_length=(
            embedder.maximum_sequence_length
        ),
        normalised_embeddings=True,
        device=embedder.device,
        torch_version=embedder.torch_version,
        sentence_transformers_version=(
            embedder.sentence_transformers_version
        ),
        created_at_utc=datetime.now(
            UTC
        ).isoformat(),
        chunks_path=relative_path(
            chunks_path,
            settings.project_root,
        ),
        embeddings_path=relative_path(
            embeddings_path,
            settings.project_root,
        ),
        embeddings_sha256=(
            embeddings_checksum
        ),
        chunk_ids=[
            chunk.chunk_id
            for chunk in collection.chunks
        ],
    )

    manifest_directory = (
        settings.project_root
        / "data"
        / "manifests"
        / CASE_ID
    )
    manifest_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest_path = (
        manifest_directory
        / f"{DOCUMENT_ID}.dense_index.json"
    )

    manifest_path.write_text(
        json.dumps(
            manifest.model_dump(
                mode="json"
            ),
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    print("Dense index created successfully.")
    print(f"Device: {embedder.device}")
    print(f"Model: {embedder.model_name}")
    print(
        f"Model revision: "
        f"{embedder.model_revision or 'unavailable'}"
    )
    print(
        f"Chunks: {len(collection.chunks)}"
    )
    print(
        f"Embedding shape: "
        f"{dense_index.embeddings.shape}"
    )
    print(
        f"Maximum observed tokens: "
        f"{max(token_lengths)}"
    )
    print(
        f"Model token limit: "
        f"{embedder.maximum_sequence_length}"
    )
    print(f"Embeddings: {embeddings_path}")
    print(f"Manifest: {manifest_path}")
    print(
        f"Embedding SHA-256: "
        f"{embeddings_checksum}"
    )


if __name__ == "__main__":
    main()
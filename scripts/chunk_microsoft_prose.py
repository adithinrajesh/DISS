from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from investment_sim.config import Settings
from investment_sim.data.document_cleaner import (
    contains_mojibake,
)
from investment_sim.data.text_chunker import (
    chunk_sections,
)
from investment_sim.schemas import (
    ChunkingConfig,
    ExtractedSection,
    SourceDocument,
)

CASE_ID = "northstar_technology_fy2025"
DOCUMENT_ID = (
    "northstar_technology_fy2025."
    "10k.0000950170-25-100235"
)

PROSE_ITEMS = {
    "1",
    "1A",
    "7",
    "7A",
}


def load_json(path: Path) -> dict:
    """Load a JSON object from a local file."""

    payload = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    if not isinstance(payload, dict):
        raise TypeError(
            f"Expected a JSON object: {path}"
        )

    return payload


def main() -> None:
    settings = Settings.from_environment()

    manifest_path = (
        settings.project_root
        / "data"
        / "manifests"
        / CASE_ID
        / f"{DOCUMENT_ID}.json"
    )

    sections_path = (
        settings.processed_data_directory
        / "documents"
        / CASE_ID
        / f"{DOCUMENT_ID}.sections.json"
    )

    source_document = (
        SourceDocument.model_validate(
            load_json(manifest_path)
        )
    )

    sections_payload = load_json(
        sections_path
    )

    sections = [
        ExtractedSection.model_validate(
            section_payload
        )
        for section_payload
        in sections_payload["sections"]
    ]

    selected_sections = [
        section
        for section in sections
        if section.item_code in PROSE_ITEMS
    ]

    if {
        section.item_code
        for section in selected_sections
    } != PROSE_ITEMS:
        raise RuntimeError(
            "One or more required prose sections are missing."
        )

    damaged_sections = [
        section.item_code
        for section in selected_sections
        if contains_mojibake(section.text)
    ]

    if damaged_sections:
        raise RuntimeError(
            "Encoding artefacts remain in sections: "
            + ", ".join(damaged_sections)
            + ". Re-run section extraction after updating "
            "the document cleaner."
        )

    configuration = ChunkingConfig(
        maximum_words=280,
        overlap_words=50,
        minimum_final_chunk_words=40,
    )

    collection = chunk_sections(
        sections=selected_sections,
        case_id=CASE_ID,
        document_id=DOCUMENT_ID,
        source_sha256=source_document.sha256,
        configuration=configuration,
    )

    output_directory = (
        settings.processed_data_directory
        / "chunks"
        / CASE_ID
    )
    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        output_directory
        / f"{DOCUMENT_ID}.prose_chunks.json"
    )

    output_path.write_text(
        json.dumps(
            collection.model_dump(
                mode="json"
            ),
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    section_counts = Counter(
        chunk.item_code
        for chunk in collection.chunks
    )

    print("Prose chunking completed.")
    print(f"Output: {output_path}")
    print(
        f"Total chunks: "
        f"{len(collection.chunks)}"
    )
    print()

    for item_code in sorted(
        section_counts
    ):
        section_chunks = [
            chunk
            for chunk in collection.chunks
            if chunk.item_code == item_code
        ]

        minimum_words = min(
            chunk.word_count
            for chunk in section_chunks
        )
        maximum_words = max(
            chunk.word_count
            for chunk in section_chunks
        )

        print(
            f"Item {item_code:<2} | "
            f"{section_counts[item_code]:>3} chunks | "
            f"{minimum_words:>3}-{maximum_words:<3} words"
        )


if __name__ == "__main__":
    main()
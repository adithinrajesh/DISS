from __future__ import annotations

import re
from collections.abc import Iterable

from investment_sim.schemas import (
    ChunkCollection,
    ChunkingConfig,
    EvidenceChunk,
    ExtractedSection,
)

WORD_PATTERN = re.compile(r"\S+")


class ChunkingError(RuntimeError):
    """Raised when source text cannot be chunked safely."""


def _word_matches(text: str) -> list[re.Match[str]]:
    """Return non-whitespace word matches with character positions."""

    return list(
        WORD_PATTERN.finditer(text)
    )


def chunk_section(
    section: ExtractedSection,
    case_id: str,
    source_sha256: str,
    configuration: ChunkingConfig,
) -> list[EvidenceChunk]:
    """
    Split one section into deterministic overlapping word windows.

    Character slices are used so original line and paragraph formatting
    is preserved inside each chunk.
    """

    word_matches = _word_matches(
        section.text
    )

    total_words = len(word_matches)

    if total_words == 0:
        raise ChunkingError(
            f"Section contains no words: {section.section_id}"
        )

    chunks: list[EvidenceChunk] = []

    start_word = 0
    chunk_index = 0

    while start_word < total_words:
        end_word = min(
            start_word
            + configuration.maximum_words,
            total_words,
        )

        character_start = word_matches[
            start_word
        ].start()

        character_end = word_matches[
            end_word - 1
        ].end()

        chunk_text = section.text[
            character_start:character_end
        ].strip()

        if len(chunk_text) < 20:
            raise ChunkingError(
                f"Generated chunk is unexpectedly short: "
                f"{section.section_id}, index {chunk_index}"
            )

        chunks.append(
            EvidenceChunk(
                chunk_id=(
                    f"{section.section_id}."
                    f"chunk_{chunk_index:04d}"
                ),
                case_id=case_id,
                document_id=section.document_id,
                section_id=section.section_id,
                item_code=section.item_code,
                section_title=section.title,
                chunk_index=chunk_index,
                text=chunk_text,
                word_start=start_word,
                word_end=end_word,
                word_count=(
                    end_word - start_word
                ),
                source_sha256=source_sha256,
                source_anchor=section.source_anchor,
                metadata={
                    "extraction_method": (
                        section.extraction_method
                    ),
                    "chunking_method": (
                        "overlapping_word_windows"
                    ),
                },
            )
        )

        if end_word >= total_words:
            break

        start_word = (
            end_word
            - configuration.overlap_words
        )
        chunk_index += 1

    return chunks


def chunk_sections(
    sections: Iterable[ExtractedSection],
    case_id: str,
    document_id: str,
    source_sha256: str,
    configuration: ChunkingConfig,
) -> ChunkCollection:
    """Create one validated chunk collection from several sections."""

    section_list = list(sections)

    if not section_list:
        raise ChunkingError(
            "At least one section is required."
        )

    chunks: list[EvidenceChunk] = []

    for section in section_list:
        if section.document_id != document_id:
            raise ChunkingError(
                "All sections must belong to the requested document."
            )

        chunks.extend(
            chunk_section(
                section=section,
                case_id=case_id,
                source_sha256=source_sha256,
                configuration=configuration,
            )
        )

    return ChunkCollection(
        case_id=case_id,
        document_id=document_id,
        source_sha256=source_sha256,
        configuration=configuration,
        included_items=[
            section.item_code
            for section in section_list
        ],
        chunks=chunks,
    )
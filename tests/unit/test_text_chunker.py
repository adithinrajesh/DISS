import pytest

from investment_sim.data.text_chunker import (
    chunk_section,
    chunk_sections,
)
from investment_sim.schemas import (
    ChunkingConfig,
    ExtractedSection,
)

SOURCE_SHA256 = "a" * 64


def build_section(
    word_count: int = 900,
) -> ExtractedSection:
    words = [
        f"word{index}"
        for index in range(word_count)
    ]

    text = " ".join(words)

    return ExtractedSection(
        section_id="document.item_7",
        document_id="document",
        item_code="7",
        title="Item 7 Management Discussion",
        text=text,
        source_anchor="exact_item_text_100",
        extraction_method=(
            "ordered_exact_item_label"
        ),
        character_count=len(text),
        word_count=word_count,
    )


def test_chunk_section_creates_overlap() -> None:
    configuration = ChunkingConfig(
        maximum_words=300,
        overlap_words=50,
        minimum_final_chunk_words=40,
    )

    chunks = chunk_section(
        section=build_section(),
        case_id="test_case",
        source_sha256=SOURCE_SHA256,
        configuration=configuration,
    )

    assert len(chunks) == 4

    assert chunks[0].word_start == 0
    assert chunks[0].word_end == 300

    assert chunks[1].word_start == 250
    assert chunks[1].word_end == 550

    assert chunks[2].word_start == 500
    assert chunks[2].word_end == 800

    assert chunks[3].word_start == 750
    assert chunks[3].word_end == 900


def test_chunk_ids_are_deterministic() -> None:
    configuration = ChunkingConfig(
        maximum_words=300,
        overlap_words=50,
    )

    first_run = chunk_section(
        section=build_section(),
        case_id="test_case",
        source_sha256=SOURCE_SHA256,
        configuration=configuration,
    )

    second_run = chunk_section(
        section=build_section(),
        case_id="test_case",
        source_sha256=SOURCE_SHA256,
        configuration=configuration,
    )

    assert [
        chunk.chunk_id
        for chunk in first_run
    ] == [
        chunk.chunk_id
        for chunk in second_run
    ]


def test_chunk_collection_preserves_provenance() -> None:
    section = build_section(
        word_count=500
    )

    collection = chunk_sections(
        sections=[section],
        case_id="test_case",
        document_id="document",
        source_sha256=SOURCE_SHA256,
        configuration=ChunkingConfig(
            maximum_words=250,
            overlap_words=50,
        ),
    )

    assert collection.document_id == "document"
    assert collection.source_sha256 == SOURCE_SHA256
    assert collection.included_items == ["7"]

    assert all(
        chunk.source_sha256
        == SOURCE_SHA256
        for chunk in collection.chunks
    )


def test_overlap_must_be_smaller_than_chunk() -> None:
    with pytest.raises(
        ValueError,
        match="overlap",
    ):
        ChunkingConfig(
            maximum_words=200,
            overlap_words=200,
        )
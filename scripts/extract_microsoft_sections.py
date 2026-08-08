from __future__ import annotations

import json
from pathlib import Path

from investment_sim.config import Settings
from investment_sim.data.filing_parser import (
    discover_available_items,
    extract_filing_sections,
)
from investment_sim.schemas import SourceDocument

CASE_ID = "northstar_technology_fy2025"
DOCUMENT_ID = (
    "northstar_technology_fy2025."
    "10k.0000950170-25-100235"
)

REQUESTED_ITEMS = [
    "1",
    "1A",
    "7",
    "7A",
    "8",
]

MINIMUM_SECTION_WORD_COUNTS = {
    "1": 1_000,
    "1A": 1_000,
    "7": 1_000,
    "7A": 100,
    "8": 1_000,
}


def load_source_manifest(
    manifest_path: Path,
) -> SourceDocument:
    """Load and validate the frozen source-document manifest."""

    payload = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    return SourceDocument.model_validate(payload)


def main() -> None:
    settings = Settings.from_environment()

    manifest_path = (
        settings.project_root
        / "data"
        / "manifests"
        / CASE_ID
        / f"{DOCUMENT_ID}.json"
    )

    source_document = load_source_manifest(
        manifest_path
    )

    filing_path = (
        settings.project_root
        / source_document.local_path
    )

    if not filing_path.exists():
        raise FileNotFoundError(
            f"Frozen filing not found: {filing_path}"
        )

    html_content = filing_path.read_text(
        encoding="utf-8",
        errors="replace",
    )

    discovered_items = discover_available_items(
        html_content
    )

    print("Discovered SEC items:")
    print(", ".join(discovered_items))

    print()

    sections = extract_filing_sections(
        html_content=html_content,
        document_id=source_document.document_id,
        requested_items=REQUESTED_ITEMS,
    )

    invalid_sections = [
        (
            section.item_code,
            section.word_count,
            MINIMUM_SECTION_WORD_COUNTS[
                section.item_code
            ],
        )
        for section in sections
        if section.word_count
        < MINIMUM_SECTION_WORD_COUNTS[
            section.item_code
        ]
    ]

    if invalid_sections:
        failure_details = ", ".join(
            (
                f"Item {item_code}: "
                f"{actual:,} words, "
                f"minimum {minimum:,}"
            )
            for (
                item_code,
                actual,
                minimum,
            ) in invalid_sections
        )

        raise RuntimeError(
            "Section extraction failed quality checks: "
            f"{failure_details}"
        )
    
    output_directory = (
        settings.processed_data_directory
        / "documents"
        / CASE_ID
    )
    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        output_directory
        / f"{DOCUMENT_ID}.sections.json"
    )

    output_payload = {
        "case_id": CASE_ID,
        "document_id": DOCUMENT_ID,
        "source_sha256": source_document.sha256,
        "requested_items": REQUESTED_ITEMS,
        "sections": [
            section.model_dump(mode="json")
            for section in sections
        ],
    }

    output_path.write_text(
        json.dumps(
            output_payload,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(f"Extracted {len(sections)} sections.")
    print(f"Output: {output_path}")
    print()

    for section in sections:
        print(
            f"Item {section.item_code:<2} | "
            f"{section.word_count:>8,} words | "
            f"{section.character_count:>10,} characters | "
            f"{section.source_anchor}"
        )


if __name__ == "__main__":
    main()
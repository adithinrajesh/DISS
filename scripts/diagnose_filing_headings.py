from __future__ import annotations

import json
import re
from pathlib import Path

from bs4 import NavigableString, Tag

from investment_sim.config import Settings
from investment_sim.data.filing_parser import (
    normalise_visible_text,
    parse_filing_soup,
)
from investment_sim.schemas import SourceDocument

CASE_ID = "northstar_technology_fy2025"
DOCUMENT_ID = (
    "northstar_technology_fy2025."
    "10k.0000950170-25-100235"
)

TARGETS: dict[str, tuple[tuple[str, ...], ...]] = {
    "1": (
        ("business",),
    ),
    "1A": (
        ("risk", "factors"),
    ),
    "7": (
        ("management", "discussion"),
    ),
    "7A": (
        ("market", "risk"),
        ("quantitative", "qualitative"),
    ),
    "8": (
        ("financial", "statements"),
    ),
}


def load_source_manifest(
    manifest_path: Path,
) -> SourceDocument:
    """Load the frozen source-document manifest."""

    payload = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    return SourceDocument.model_validate(payload)


def build_visible_strings(
    html_content: str,
) -> list[tuple[NavigableString, str]]:
    """Return visible text nodes in document order."""

    soup = parse_filing_soup(html_content)

    ignored_parents = {
        "script",
        "style",
        "noscript",
        "svg",
    }

    visible_strings: list[
        tuple[NavigableString, str]
    ] = []

    for node in soup.find_all(string=True):
        if not isinstance(node, NavigableString):
            continue

        parent = node.parent

        if parent is None:
            continue

        if parent.name in ignored_parents:
            continue

        text = normalise_visible_text(str(node))

        if not text:
            continue

        visible_strings.append((node, text))

    return visible_strings


def item_pattern(item_code: str) -> re.Pattern[str]:
    """Create an exact item-label pattern."""

    escaped_code = re.escape(item_code)

    return re.compile(
        rf"\bitem\s*{escaped_code}"
        rf"(?![a-z0-9])",
        flags=re.IGNORECASE,
    )


def contains_expected_title(
    item_code: str,
    text: str,
) -> bool:
    """Return whether text contains an expected section title."""

    lowered = text.lower()

    return any(
        all(term in lowered for term in terms)
        for terms in TARGETS[item_code]
    )


def describe_tag(tag: Tag | None) -> str:
    """Return a compact description of an HTML tag."""

    if tag is None:
        return "None"

    identifier = tag.get("id")
    classes = tag.get("class")
    style = tag.get("style")

    attributes: list[str] = []

    if identifier:
        attributes.append(f"id={identifier!r}")

    if classes:
        attributes.append(f"class={classes!r}")

    if style:
        shortened_style = str(style)[:120]
        attributes.append(
            f"style={shortened_style!r}"
        )

    attribute_text = (
        " " + " ".join(attributes)
        if attributes
        else ""
    )

    return f"<{tag.name}{attribute_text}>"


def ancestor_path(
    node: NavigableString,
    levels: int = 5,
) -> str:
    """Return a compact path through the node's ancestors."""

    ancestors: list[str] = []
    parent = node.parent

    for _ in range(levels):
        if not isinstance(parent, Tag):
            break

        ancestors.append(describe_tag(parent))
        parent = parent.parent

    return " -> ".join(ancestors)


def find_candidates(
    visible_strings: list[
        tuple[NavigableString, str]
    ],
    item_code: str,
    window_size: int = 14,
) -> list[tuple[int, str]]:
    """Find text windows containing an item label and title."""

    pattern = item_pattern(item_code)
    candidates: list[tuple[int, str]] = []
    seen_windows: set[str] = set()

    for index in range(len(visible_strings)):
        nearby_label_text = " ".join(
            text
            for _, text in visible_strings[
                index:index + 4
            ]
        )

        if pattern.search(nearby_label_text) is None:
            continue

        window = visible_strings[
            index:index + window_size
        ]

        combined = " | ".join(
            text for _, text in window
        )

        if not contains_expected_title(
            item_code,
            combined,
        ):
            continue

        normalised_window = combined.lower()

        if normalised_window in seen_windows:
            continue

        seen_windows.add(normalised_window)
        candidates.append((index, combined))

    return candidates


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

    html_content = filing_path.read_text(
        encoding="utf-8",
        errors="replace",
    )

    visible_strings = build_visible_strings(
        html_content
    )

    output_lines: list[str] = [
        f"Filing: {filing_path}",
        (
            "Visible text nodes: "
            f"{len(visible_strings):,}"
        ),
        "",
    ]

    for item_code in TARGETS:
        candidates = find_candidates(
            visible_strings,
            item_code,
        )

        output_lines.append(
            f"=== ITEM {item_code} ==="
        )
        output_lines.append(
            f"Candidates found: {len(candidates)}"
        )
        output_lines.append("")

        for candidate_number, (
            index,
            combined,
        ) in enumerate(
            candidates[:10],
            start=1,
        ):
            node = visible_strings[index][0]

            output_lines.extend(
                [
                    (
                        f"Candidate {candidate_number} "
                        f"at text index {index:,}"
                    ),
                    f"Ancestors: {ancestor_path(node)}",
                    f"Window: {combined[:1_200]}",
                    "",
                ]
            )

        if not candidates:
            output_lines.append(
                "No combined text-window candidate found."
            )
            output_lines.append("")

    output_directory = (
        settings.project_root
        / "artifacts"
        / "diagnostics"
    )
    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        output_directory
        / "microsoft_heading_diagnostics.txt"
    )

    output_path.write_text(
        "\n".join(output_lines),
        encoding="utf-8",
    )

    print(
        f"Diagnostic report written to: {output_path}"
    )
    print()

    print("\n".join(output_lines))


if __name__ == "__main__":
    main()
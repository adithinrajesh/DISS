from __future__ import annotations

import html
import re
import unicodedata

from ftfy import fix_text

MULTIPLE_SPACES = re.compile(r"[ \t]+")
MULTIPLE_NEWLINES = re.compile(r"\n{3,}")

MOJIBAKE_MARKERS = (
    "â€",
    "â€™",
    "â€œ",
    "â€˜",
    "Â",
    "ï»¿",
    "Ã",
)


def repair_text_encoding(text: str) -> str:
    """
    Repair common Unicode and character-encoding artefacts.

    SEC inline XBRL documents occasionally contain UTF-8 text that has
    been decoded incorrectly. ftfy repairs common mojibake while NFC
    normalisation gives equivalent Unicode characters one stable form.
    """

    repaired = fix_text(
        text,
        normalization="NFC",
        uncurl_quotes=False,
    )
    return unicodedata.normalize(
        "NFC",
        repaired,
    )


def contains_mojibake(text: str) -> bool:
    """Return whether text still contains common encoding artefacts."""

    return any(
        marker in text
        for marker in MOJIBAKE_MARKERS
    )


def normalise_line(line: str) -> str:
    """Normalise whitespace, entities, and encoding in one line."""

    decoded = html.unescape(line)
    decoded = repair_text_encoding(decoded)

    decoded = decoded.replace("\u00a0", " ")
    decoded = decoded.replace("\u200b", "")
    decoded = decoded.replace("\ufeff", "")

    return MULTIPLE_SPACES.sub(
        " ",
        decoded,
    ).strip()


def clean_extracted_text(text: str) -> str:
    """
    Clean filing text while preserving paragraph boundaries.

    Consecutive duplicate lines are removed because inline XBRL
    rendering can occasionally repeat visible content.
    """

    repaired_text = repair_text_encoding(text)

    cleaned_lines: list[str] = []
    previous_line: str | None = None

    for raw_line in repaired_text.splitlines():
        line = normalise_line(raw_line)

        if not line:
            continue

        if line == previous_line:
            continue

        cleaned_lines.append(line)
        previous_line = line

    cleaned_text = "\n".join(
        cleaned_lines
    )

    return MULTIPLE_NEWLINES.sub(
        "\n\n",
        cleaned_text,
    ).strip()
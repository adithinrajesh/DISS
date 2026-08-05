from __future__ import annotations

import html
import re

MULTIPLE_SPACES = re.compile(r"[ \t]+")
MULTIPLE_NEWLINES = re.compile(r"\n{3,}")


def normalise_line(line: str) -> str:
    """Normalise whitespace and HTML entities in one line."""

    decoded = html.unescape(line)
    decoded = decoded.replace("\u00a0", " ")
    decoded = decoded.replace("\u200b", "")
    decoded = decoded.replace("\ufeff", "")

    return MULTIPLE_SPACES.sub(" ", decoded).strip()


def clean_extracted_text(text: str) -> str:
    """
    Clean filing text while preserving paragraph boundaries.

    Consecutive duplicate lines are removed because inline XBRL
    rendering can occasionally repeat visible content.
    """

    cleaned_lines: list[str] = []
    previous_line: str | None = None

    for raw_line in text.splitlines():
        line = normalise_line(raw_line)

        if not line:
            continue

        if line == previous_line:
            continue

        cleaned_lines.append(line)
        previous_line = line

    cleaned_text = "\n".join(cleaned_lines)
    return MULTIPLE_NEWLINES.sub("\n\n", cleaned_text).strip()
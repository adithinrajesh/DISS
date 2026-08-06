from __future__ import annotations

import re

TOKEN_PATTERN = re.compile(
    r"[a-z0-9]+(?:[.-][a-z0-9]+)*",
    flags=re.IGNORECASE,
)


def tokenize_financial_text(
    text: str,
) -> list[str]:
    """
    Tokenize financial text for lexical retrieval.

    Hyphenated terms and decimal-like expressions are retained where
    possible, while casing and surrounding punctuation are removed.
    """

    return [
        match.group(0).lower()
        for match in TOKEN_PATTERN.finditer(text)
    ]
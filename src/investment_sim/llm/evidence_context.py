from __future__ import annotations

from collections.abc import Sequence

from investment_sim.schemas import (
    HybridSearchResult,
)


class EvidenceContextError(RuntimeError):
    """Raised when evidence context cannot be constructed."""


def build_evidence_context(
    results: Sequence[
        HybridSearchResult
    ],
    maximum_characters_per_chunk: int = 2_500,
    evidence_id_aliases: (
        dict[str, str] | None
    ) = None,
) -> str:
    """
    Format retrieved chunks for grounded LLM assessment.

    Chunk identifiers are preserved so the model can cite evidence
    using only known provenance-linked IDs.
    """

    if not results:
        raise EvidenceContextError(
            "At least one retrieved evidence chunk is required."
        )

    if maximum_characters_per_chunk < 200:
        raise ValueError(
            "Evidence character limit is too small."
        )

    sections: list[str] = []

    for result in results:
        chunk = result.chunk

        text = chunk.text.strip()

        if (
            len(text)
            > maximum_characters_per_chunk
        ):
            text = (
                text[
                    :maximum_characters_per_chunk
                ]
                + "..."
            )

    display_evidence_id = (
    evidence_id_aliases.get(
        chunk.chunk_id,
        chunk.chunk_id,
    )
    if evidence_id_aliases
    else chunk.chunk_id
)
    sections.append(
            "\n".join(
                [
                    (
                        f"EVIDENCE_ID: "
                        f"{display_evidence_id}"
                    ),
                    (
                        f"SEC_ITEM: "
                        f"{chunk.item_code}"
                    ),
                    (
                        f"SECTION: "
                        f"{chunk.section_title}"
                    ),
                    (
                        f"HYBRID_RANK: "
                        f"{result.rank}"
                    ),
                    "CONTENT:",
                    text,
                ]
            )
        )

    return "\n\n---\n\n".join(
        sections
    )
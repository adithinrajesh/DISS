from __future__ import annotations

import re
import warnings
from collections.abc import Iterable

from bs4 import (
    BeautifulSoup,
    NavigableString,
    Tag,
    XMLParsedAsHTMLWarning,
)

from investment_sim.data.document_cleaner import clean_extracted_text
from investment_sim.schemas import ExtractedSection


class SectionExtractionError(RuntimeError):
    """Raised when filing sections cannot be extracted reliably."""


ITEM_LINK_PATTERN = re.compile(
    r"^item\s+(\d+[a-z]?)\b",
    flags=re.IGNORECASE,
)

ITEM_HEADING_PATTERN = re.compile(
    r"^(?:part\s+[ivx]+\s+)?"
    r"item\s+(\d+[a-z]?)"
    r"\s*(?:[.\-:–—]\s*)?"
    r"(.*)$",
    flags=re.IGNORECASE,
)

EXACT_ITEM_LABEL_PATTERN = re.compile(
    r"^item\s+(\d+[a-z]?)\s*[.]?\s*$",
    flags=re.IGNORECASE,
)

CORE_10K_ITEMS = {
    "1",
    "1A",
    "7",
    "7A",
    "8",
}

SEC_ITEM_ORDER = [
    "1",
    "1A",
    "1B",
    "1C",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "7A",
    "8",
    "9",
    "9A",
    "9B",
    "9C",
    "10",
    "11",
    "12",
    "13",
    "14",
    "15",
    "16",
]

EXPECTED_ITEM_TITLE_TERMS: dict[
    str,
    tuple[tuple[str, ...], ...],
] = {
    "1": (("business",),),
    "1A": (("risk", "factor"),),
    "1B": (("unresolved", "staff", "comment"),),
    "1C": (("cybersecurity",),),
    "2": (("properties",),),
    "3": (("legal", "proceedings"),),
    "4": (("mine", "safety"),),
    "5": (("market", "equity"),),
    "6": (("reserved",),),
    "7": (("management", "discussion"),),
    "7A": (
        ("market", "risk"),
        ("quantitative", "qualitative"),
    ),
    "8": (("financial", "statements"),),
    "9": (
        ("disagreements", "accountants"),
        ("changes", "accountants"),
    ),
    "9A": (("controls", "procedures"),),
    "9B": (("other", "information"),),
    "9C": (("foreign", "jurisdiction"),),
    "10": (("directors",),),
    "11": (("executive", "compensation"),),
    "12": (("security", "ownership"),),
    "13": (
        ("relationships", "transactions"),
        ("related", "transactions"),
    ),
    "14": (("accountant", "fees"),),
    "15": (
        ("exhibits",),
        ("financial", "statement", "schedules"),
    ),
    "16": (("form", "10-k", "summary"),),
}


CROSS_REFERENCE_PHRASES = (
    "refer to",
    "in our annual report",
    "of this form 10-k",
    "discussed in item",
    "described in item",
)

HEADING_TAGS = (
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "p",
    "div",
    "span",
    "td",
    "th",
    "tr",
    "font",
    "b",
    "strong",
)

def parse_filing_soup(
    html_content: str,
) -> BeautifulSoup:
    """
    Parse SEC inline XBRL as HTML.

    SEC inline XBRL often begins with XML declarations even though
    its visible document structure is XHTML/HTML. BeautifulSoup may
    therefore emit XMLParsedAsHTMLWarning. HTML parsing is intentional
    here because we are extracting rendered filing content.
    """

    with warnings.catch_warnings():
        warnings.simplefilter(
            "ignore",
            XMLParsedAsHTMLWarning,
        )

        return BeautifulSoup(
            html_content,
            "lxml",
        )


def normalise_visible_text(value: str) -> str:
    """Collapse visible text into a consistent form."""

    return " ".join(value.split()).strip()


def parse_item_code(value: str) -> str | None:
    """Extract an SEC item code from visible text."""

    normalised = normalise_visible_text(value)
    match = ITEM_LINK_PATTERN.match(normalised)

    if match is None:
        return None

    return match.group(1).upper()


def _find_anchor_target(
    soup: BeautifulSoup,
    anchor_id: str,
) -> Tag | None:
    """Find an HTML element targeted by a table-of-contents link."""

    target = soup.find(id=anchor_id)

    if isinstance(target, Tag):
        return target

    target = soup.find(attrs={"name": anchor_id})

    if isinstance(target, Tag):
        return target

    return None


def discover_item_anchors(
    soup: BeautifulSoup,
) -> dict[str, str]:
    """
    Discover filing section anchors from table-of-contents links.

    Some filings provide conventional links such as:

        <a href="#section-id">Item 7. Management Discussion</a>

    Other inline XBRL filings do not. In those cases, the parser later
    falls back to visible section headings.
    """

    discovered: dict[str, str] = {}

    for link in soup.find_all("a", href=True):
        if not isinstance(link, Tag):
            continue

        href = str(link.get("href", "")).strip()

        if not href.startswith("#"):
            continue

        anchor_id = href[1:].strip()

        if not anchor_id:
            continue

        item_code = parse_item_code(
            link.get_text(" ", strip=True)
        )

        if item_code is None:
            continue

        if item_code in discovered:
            continue

        if _find_anchor_target(soup, anchor_id) is None:
            continue

        discovered[item_code] = anchor_id

    return discovered


def _contains_navigation_link(tag: Tag) -> bool:
    """
    Return whether a candidate is probably a table-of-contents entry.

    Actual filing headings normally do not contain clickable href links.
    """

    if tag.name == "a" and tag.has_attr("href"):
        return True

    if tag.find_parent("a", href=True) is not None:
        return True

    return tag.find("a", href=True) is not None


def _is_duplicate_wrapper(
    tag: Tag,
    visible_text: str,
) -> bool:
    """
    Return whether a tag merely wraps a more specific heading tag.

    Inline XBRL commonly creates nested div, p, span, and strong tags
    containing identical visible text. Keeping only the deepest useful
    candidate avoids recording the same heading several times.
    """

    for child in tag.find_all(recursive=False):
        if not isinstance(child, Tag):
            continue

        child_text = normalise_visible_text(
            child.get_text(" ", strip=True)
        )

        if child_text != visible_text:
            continue

        if parse_item_code(child_text) is not None:
            return True

    return False

def _matches_expected_title(
    item_code: str,
    visible_text: str,
) -> bool:
    """
    Return whether text contains the expected title for an SEC item.

    This rejects running page headers such as 'Item 7' while accepting
    complete headings such as 'Item 7. Management's Discussion...'.
    """

    match = ITEM_HEADING_PATTERN.match(
        visible_text
    )

    if match is None:
        return False

    title_text = match.group(2).strip().lower()

    if not title_text:
        return False

    alternatives = EXPECTED_ITEM_TITLE_TERMS.get(
        item_code
    )

    if alternatives is None:
        return bool(title_text)

    return any(
        all(
            term in title_text
            for term in required_terms
        )
        for required_terms in alternatives
    )


def _uppercase_ratio(value: str) -> float:
    """Return the proportion of alphabetic characters that are uppercase."""

    letters = [
        character
        for character in value
        if character.isalpha()
    ]

    if not letters:
        return 0.0

    uppercase_letters = [
        character
        for character in letters
        if character.isupper()
    ]

    return len(uppercase_letters) / len(letters)


def _heading_candidate_score(
    tag: Tag,
    visible_text: str,
) -> int:
    """
    Score how likely a candidate is to be a real section heading.

    Actual filing headings are usually short, prominent, and uppercase.
    Narrative cross-references usually form part of longer sentences.
    """

    score = 10

    if _uppercase_ratio(visible_text) >= 0.70:
        score += 4

    if tag.name in {
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
    }:
        score += 3

    if tag.name == "tr":
        score += 4

    if tag.name in {"b", "strong"}:
        score += 2

    style = str(
        tag.get("style", "")
    ).lower()

    if (
        "font-weight:700" in style
        or "font-weight: 700" in style
        or "font-weight:bold" in style
        or "font-weight: bold" in style
    ):
        score += 2

    if len(visible_text) <= 140:
        score += 1

    lowered_text = visible_text.lower()

    if any(
        phrase in lowered_text
        for phrase in CROSS_REFERENCE_PHRASES
    ):
        score -= 10

    if len(visible_text) > 200:
        score -= 4

    return score

def discover_item_headings(
    soup: BeautifulSoup,
) -> dict[str, Tag]:
    """
    Discover genuine visible SEC item headings.

    Candidates must contain the expected section title. This excludes
    repeated page headers such as 'Item 7' and most narrative
    cross-references.

    Candidates are then selected in normal SEC document order.
    """

    all_tags = list(
        soup.find_all(True)
    )

    positions = {
        id(tag): index
        for index, tag in enumerate(all_tags)
    }

    candidates: dict[
        str,
        list[tuple[int, int, Tag]],
    ] = {}

    for tag in soup.find_all(HEADING_TAGS):
        if not isinstance(tag, Tag):
            continue

        if _contains_navigation_link(tag):
            continue

        visible_text = normalise_visible_text(
            tag.get_text(" ", strip=True)
        )

        if not visible_text:
            continue

        if len(visible_text) > 250:
            continue

        match = ITEM_HEADING_PATTERN.match(
            visible_text
        )

        if match is None:
            continue

        item_code = match.group(1).upper()

        if item_code not in SEC_ITEM_ORDER:
            continue

        if not _matches_expected_title(
            item_code,
            visible_text,
        ):
            continue

        position = positions[id(tag)]

        score = _heading_candidate_score(
            tag,
            visible_text,
        )

        candidates.setdefault(
            item_code,
            [],
        ).append(
            (
                score,
                position,
                tag,
            )
        )

    selected: dict[str, Tag] = {}
    previous_position = -1

    for item_code in SEC_ITEM_ORDER:
        eligible_candidates = [
            candidate
            for candidate in candidates.get(
                item_code,
                [],
            )
            if candidate[1] > previous_position
        ]

        if not eligible_candidates:
            continue

        score, position, chosen_tag = max(
            eligible_candidates,
            key=lambda candidate: (
                candidate[0],
                -candidate[1],
            ),
        )

        del score

        selected[item_code] = chosen_tag
        previous_position = position

    return selected

def _remove_non_content_elements(
    soup: BeautifulSoup,
) -> None:
    """Remove elements that should never enter retrieval text."""

    for element in soup.find_all(
        [
            "script",
            "style",
            "noscript",
            "svg",
        ]
    ):
        element.decompose()


def _extract_text_between(
    start_tag: Tag,
    end_tag: Tag | None,
) -> str:
    """Extract visible text between two document locations."""

    text_parts: list[str] = []

    for element in start_tag.next_elements:
        if end_tag is not None and element is end_tag:
            break

        if not isinstance(
            element,
            NavigableString,
        ):
            continue

        parent = element.parent

        if parent is None:
            continue

        if parent.name in {
            "script",
            "style",
            "noscript",
            "svg",
        }:
            continue

        visible_text = normalise_visible_text(
            str(element)
        )

        if visible_text:
            text_parts.append(visible_text)

    return clean_extracted_text(
        "\n".join(text_parts)
    )

def _visible_text_nodes(
    soup: BeautifulSoup,
) -> list[tuple[NavigableString, str]]:
    """Return visible text nodes in document order."""

    ignored_parents = {
        "script",
        "style",
        "noscript",
        "svg",
    }

    nodes: list[
        tuple[NavigableString, str]
    ] = []

    for node in soup.find_all(string=True):
        if not isinstance(
            node,
            NavigableString,
        ):
            continue

        parent = node.parent

        if parent is None:
            continue

        if parent.name in ignored_parents:
            continue

        visible_text = normalise_visible_text(
            str(node)
        )

        if not visible_text:
            continue

        nodes.append(
            (
                node,
                visible_text,
            )
        )

    return nodes


def _parse_exact_item_label(
    visible_text: str,
) -> str | None:
    """Return an SEC item code from an isolated item label."""

    match = EXACT_ITEM_LABEL_PATTERN.match(
        visible_text
    )

    if match is None:
        return None

    item_code = match.group(1).upper()

    if item_code not in SEC_ITEM_ORDER:
        return None

    return item_code

def _nearest_table(
    node: NavigableString,
) -> Tag | None:
    """Return the closest table containing a visible text node."""

    parent = node.parent

    if not isinstance(parent, Tag):
        return None

    if parent.name == "table":
        return parent

    table = parent.find_parent("table")

    if isinstance(table, Tag):
        return table

    return None


def _find_document_content_start(
    visible_nodes: list[
        tuple[NavigableString, str]
    ],
) -> int:
    """
    Find the first real Item 1 after the filing's index table.

    The index itself also contains an Item 1 entry. We locate the table
    containing that index entry, skip every visible node in that table,
    and select the first exact Item 1 after it.
    """

    item_one_positions = [
        position
        for position, (_, text)
        in enumerate(visible_nodes)
        if _parse_exact_item_label(text) == "1"
    ]

    if not item_one_positions:
        return 0

    index_positions = [
        position
        for position, (_, text)
        in enumerate(visible_nodes)
        if text.strip().lower() == "index"
    ]

    if not index_positions:
        return item_one_positions[0]

    index_position = index_positions[0]

    index_item_one_position = next(
        (
            position
            for position in item_one_positions
            if position > index_position
        ),
        None,
    )

    if index_item_one_position is None:
        return item_one_positions[0]

    index_item_node = visible_nodes[
        index_item_one_position
    ][0]

    index_table = _nearest_table(
        index_item_node
    )

    if index_table is not None:
        index_table_positions: list[int] = []

        for position, (
            node,
            _,
        ) in enumerate(visible_nodes):
            if _nearest_table(node) is index_table:
                index_table_positions.append(
                    position
                )

        if index_table_positions:
            index_table_end = max(
                index_table_positions
            )

            body_item_one_positions = [
                position
                for position in item_one_positions
                if position > index_table_end
            ]

            if body_item_one_positions:
                return body_item_one_positions[0]

    item_one_after_index = [
        position
        for position in item_one_positions
        if position > index_position
    ]

    if len(item_one_after_index) >= 2:
        return item_one_after_index[1]

    if item_one_after_index:
        return item_one_after_index[0]

    return item_one_positions[0]

def _build_ordered_exact_label_targets(
    soup: BeautifulSoup,
    tag_positions: dict[int, int],
) -> list[tuple[str, str, Tag, int, str]]:
    """
    Build section targets from isolated Item labels after the index.

    The first qualifying occurrence of each item is selected in normal
    SEC order. Later repeated page headers for the same item are ignored.
    """

    visible_nodes = _visible_text_nodes(
        soup
    )

    content_start = _find_document_content_start(
        visible_nodes
    )

    candidates: dict[
        str,
        list[
            tuple[
                int,
                NavigableString,
            ]
        ],
    ] = {}

    for text_position, (
        node,
        visible_text,
    ) in enumerate(visible_nodes):
        if text_position < content_start:
            continue

        item_code = _parse_exact_item_label(
            visible_text
        )

        if item_code is None:
            continue

        candidates.setdefault(
            item_code,
            [],
        ).append(
            (
                text_position,
                node,
            )
        )

    selected: list[
        tuple[str, str, Tag, int, str]
    ] = []

    previous_text_position = (
        content_start - 1
    )

    for item_code in SEC_ITEM_ORDER:
        eligible = [
            candidate
            for candidate in candidates.get(
                item_code,
                [],
            )
            if candidate[0]
            > previous_text_position
        ]

        if not eligible:
            continue

        text_position, text_node = min(
            eligible,
            key=lambda candidate: candidate[0],
        )

        target = text_node.parent

        if not isinstance(target, Tag):
            continue

        tag_position = tag_positions.get(
            id(target)
        )

        if tag_position is None:
            continue

        selected.append(
            (
                item_code,
                (
                    "exact_item_text_"
                    f"{text_position}"
                ),
                target,
                tag_position,
                "ordered_exact_item_label",
            )
        )

        previous_text_position = text_position

    selected.sort(
        key=lambda record: record[3]
    )

    return selected

def _build_item_targets(
    soup: BeautifulSoup,
) -> list[tuple[str, str, Tag, int, str]]:
    """
    Build section targets using the strongest available method.

    Priority:

    1. Ordered exact Item labels after the index
    2. Conventional table-of-contents anchors
    3. Visible full-title headings
    """

    all_tags = list(
        soup.find_all(True)
    )

    positions = {
        id(tag): index
        for index, tag in enumerate(all_tags)
    }

    exact_label_targets = (
        _build_ordered_exact_label_targets(
            soup,
            positions,
        )
    )

    exact_codes = {
        target[0]
        for target in exact_label_targets
    }

    if CORE_10K_ITEMS.issubset(
        exact_codes
    ):
        return exact_label_targets

    anchor_targets = discover_item_anchors(
        soup
    )

    heading_targets = discover_item_headings(
        soup
    )

    discovered_codes = (
        set(anchor_targets)
        | set(heading_targets)
    )

    targets: list[
        tuple[str, str, Tag, int, str]
    ] = []

    for item_code in discovered_codes:
        target: Tag | None = None
        source_anchor: str
        extraction_method: str

        anchor_id = anchor_targets.get(
            item_code
        )

        if anchor_id is not None:
            target = _find_anchor_target(
                soup,
                anchor_id,
            )
            source_anchor = anchor_id
            extraction_method = "toc_anchor"
        else:
            target = heading_targets.get(
                item_code
            )

            if target is None:
                continue

            existing_identifier = (
                target.get("id")
                or target.get("name")
            )

            source_anchor = (
                str(existing_identifier)
                if existing_identifier
                else (
                    "visible_heading_"
                    f"{positions[id(target)]}"
                )
            )

            extraction_method = (
                "visible_heading_fallback"
            )

        if target is None:
            continue

        position = positions.get(
            id(target)
        )

        if position is None:
            continue

        targets.append(
            (
                item_code,
                source_anchor,
                target,
                position,
                extraction_method,
            )
        )

    targets.sort(
        key=lambda record: record[3]
    )

    return targets

def _next_target(
    ordered_targets: list[
        tuple[str, str, Tag, int, str]
    ],
    current_position: int,
) -> tuple[str, str, Tag, int, str] | None:
    """Return the next discovered SEC item in document order."""

    for target in ordered_targets:
        if target[3] > current_position:
            return target

    return None


def _item_sort_key(item_code: str) -> int:
    """Return the normal SEC ordering position for an item code."""

    try:
        return SEC_ITEM_ORDER.index(item_code)
    except ValueError:
        return len(SEC_ITEM_ORDER)


def discover_available_items(
    html_content: str,
) -> list[str]:
    """Return SEC item codes discoverable in a filing."""

    soup = parse_filing_soup(
        html_content
    )
    _remove_non_content_elements(soup)

    targets = _build_item_targets(soup)

    return sorted(
        {
            target[0]
            for target in targets
        },
        key=_item_sort_key,
    )


def extract_filing_sections(
    html_content: str,
    document_id: str,
    requested_items: Iterable[str],
) -> list[ExtractedSection]:
    """
    Extract requested SEC filing sections.

    Conventional TOC anchors are used when available. If the filing
    does not expose usable anchors, visible ITEM headings are used as
    a fallback.
    """

    soup = parse_filing_soup(
        html_content
    )
    _remove_non_content_elements(soup)

    ordered_targets = _build_item_targets(
        soup
    )

    if not ordered_targets:
        raise SectionExtractionError(
            "No SEC item anchors or visible item headings "
            "were discovered in the filing."
        )

    target_lookup = {
        item_code: (
            source_anchor,
            target,
            position,
            extraction_method,
        )
        for (
            item_code,
            source_anchor,
            target,
            position,
            extraction_method,
        ) in ordered_targets
    }

    sections: list[ExtractedSection] = []

    for requested_item in requested_items:
        item_code = requested_item.upper()

        if item_code not in target_lookup:
            available_items = ", ".join(
                sorted(
                    target_lookup,
                    key=_item_sort_key,
                )
            )

            raise SectionExtractionError(
                f"Requested Item {item_code} "
                f"was not found. Available items: "
                f"{available_items}"
            )

        (
            start_anchor,
            start_target,
            start_position,
            extraction_method,
        ) = target_lookup[item_code]

        next_target = _next_target(
            ordered_targets,
            start_position,
        )

        end_anchor = (
            next_target[1]
            if next_target is not None
            else None
        )

        end_tag = (
            next_target[2]
            if next_target is not None
            else None
        )

        extracted_text = _extract_text_between(
            start_tag=start_target,
            end_tag=end_tag,
        )

        if len(extracted_text) < 50:
            raise SectionExtractionError(
                f"Extracted Item {item_code} "
                "is unexpectedly short."
            )

        first_line = extracted_text.splitlines()[0]

        section = ExtractedSection(
            section_id=(
                f"{document_id}."
                f"item_{item_code.lower()}"
            ),
            document_id=document_id,
            item_code=item_code,
            title=first_line,
            text=extracted_text,
            source_anchor=start_anchor,
            end_anchor=end_anchor,
            extraction_method=extraction_method,
            character_count=len(
                extracted_text
            ),
            word_count=len(
                extracted_text.split()
            ),
            source_metadata={
                "parser": (
                    "beautifulsoup_lxml_html"
                ),
                "boundary_method": (
                    "next_discovered_item"
                ),
            },
        )

        sections.append(section)

    return sections
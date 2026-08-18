from __future__ import annotations

import html
import hashlib
import re
import textwrap
from collections.abc import Iterable

import streamlit as st

from investment_sim.financials.xbrl_facts import (
    FinancialFactSet,
)
from investment_sim.schemas import (
    CaseSpec,
    DecisionOption,
    Recommendation,
)
from investment_sim.simulation.orchestrator import (
    CommitteePrompt,
    TurnOutcome,
)


def escape_text(value: object) -> str:
    return html.escape(
        str(value)
    )


def enum_value(value: object) -> str:
    raw = getattr(
        value,
        "value",
        value,
    )
    return str(raw)


def readable(value: object) -> str:
    return (
        enum_value(value)
        .replace("_", " ")
        .title()
    )


def decision_options() -> list[str]:
    return [
        option.value
        for option in DecisionOption
    ]


def recommendation_from_form(
    *,
    decision: str,
    thesis: str,
    supporting_claims_text: str,
    material_risk: str,
    unresolved_uncertainty: str,
    confidence: int,
) -> Recommendation:
    claims = [
        line.strip()
        for line
        in supporting_claims_text.splitlines()
        if line.strip()
    ]

    return Recommendation(
        decision=decision,
        thesis=thesis.strip(),
        supporting_claims=claims,
        material_risk=(
            material_risk.strip()
        ),
        unresolved_uncertainty=(
            unresolved_uncertainty.strip()
        ),
        confidence=confidence,
    )


def render_section_header(
    *,
    eyebrow: str,
    title: str,
    copy: str | None = None,
) -> None:
    copy_html = (
        f"""
        <p class="ns-section-copy">
            {escape_text(copy)}
        </p>
        """
        if copy
        else ""
    )

    st.html(
        f"""
        <section class="ns-section-heading">
            <div class="ns-eyebrow">
                {escape_text(eyebrow)}
            </div>

            <h2 class="ns-section-title">
                {escape_text(title)}
            </h2>

            {copy_html}
        </section>
        """
    )


def render_meta_grid(
    backend,
) -> None:
    st.html(
        f"""
        <div class="ns-meta-grid ns-animate">
            <div class="ns-meta-cell">
                <div class="ns-meta-label">
                    Company
                </div>
                <div class="ns-meta-value">
                    {escape_text(backend.case.company_name)}
                </div>
            </div>

            <div class="ns-meta-cell">
                <div class="ns-meta-label">
                    Filing
                </div>
                <div class="ns-meta-value">
                    FY2025 10-K
                </div>
            </div>

            <div class="ns-meta-cell">
                <div class="ns-meta-label">
                    Material issues
                </div>
                <div class="ns-meta-value">
                    {len(backend.case.material_issues)}
                </div>
            </div>

            <div class="ns-meta-cell">
                <div class="ns-meta-label">
                    Committee limit
                </div>
                <div class="ns-meta-value">
                    {backend.case.maximum_questions}
                    questions
                </div>
            </div>
        </div>
        """
    )


def render_case_metadata(
    backend,
) -> None:
    case = backend.case
    scenario = case.scenario

    constraints = "".join(
        f"""
        <li>
            {escape_text(constraint)}
        </li>
        """
        for constraint
        in scenario.constraints
    )

    st.html(
        f"""
        <div class="ns-paper ns-case-record ns-animate">
            <div class="ns-record-grid">
                <div>
                    <div class="ns-record-label">
                        Source
                    </div>
                    <div class="ns-record-value">
                        {escape_text(case.source_reference)}
                    </div>
                </div>

                <div>
                    <div class="ns-record-label">
                        Information cut-off
                    </div>
                    <div class="ns-record-value">
                        {escape_text(case.cutoff_date)}
                    </div>
                </div>

                <div>
                    <div class="ns-record-label">
                        Analyst role
                    </div>
                    <div class="ns-record-value">
                        {escape_text(case.learner_role)}
                    </div>
                </div>

                <div>
                    <div class="ns-record-label">
                        Committee role
                    </div>
                    <div class="ns-record-value">
                        {escape_text(case.committee_role)}
                    </div>
                </div>
            </div>

            <div class="ns-record-divider"></div>

            <div class="ns-record-block">
                <div class="ns-record-label">
                    Decision context
                </div>
                <div class="ns-record-body">
                    {escape_text(scenario.decision)}
                </div>
            </div>

            <div class="ns-record-block">
                <div class="ns-record-label">
                    Simulation purpose
                </div>
                <div class="ns-record-body">
                    {escape_text(scenario.purpose)}
                </div>
            </div>

            <div class="ns-record-block">
                <div class="ns-record-label">
                    Constraints
                </div>
                <ul class="ns-record-list">
                    {constraints}
                </ul>
            </div>
        </div>
        """
    )


def render_material_issues(
    case: CaseSpec,
) -> None:
    rows = []

    for index, issue in enumerate(
        sorted(
            case.material_issues,
            key=lambda item: (
                item.priority
            ),
        ),
        start=1,
    ):
        title = (
            getattr(
                issue,
                "title",
                None,
            )
            or getattr(
                issue,
                "name",
                None,
            )
            or issue.issue_id.replace(
                "_",
                " ",
            ).title()
        )

        concepts = getattr(
            issue,
            "concepts",
            [],
        )
        concepts_text = (
            " · ".join(
                readable(concept)
                for concept in concepts[:3]
            )
        )

        rows.append(
            f"""
            <div class="ns-issue-row">
                <div class="ns-issue-index">
                    {index:02d}
                </div>

                <div class="ns-issue-main">
                    <div class="ns-issue-title">
                        {escape_text(title)}
                    </div>

                    <div class="ns-issue-description">
                        {escape_text(concepts_text)}
                    </div>
                </div>

                <div class="ns-issue-code">
                    {escape_text(issue.issue_id)}
                </div>
            </div>
            """
        )

    st.html(
        f"""
        <div class="ns-paper ns-issue-list ns-animate">
            {"".join(rows)}
        </div>
        """
    )


def render_structured_facts(
    fact_set: FinancialFactSet,
) -> None:
    rows = []

    for fact in fact_set.facts:
        if fact.unit == "USD":
            value = (
                "$"
                f"{fact.value / 1_000_000_000:,.3f}"
                "bn"
            )
        else:
            value = (
                f"{fact.value:,.3f} "
                f"{fact.unit}"
            )

        method = (
            "Calculated"
            if fact.derived
            else "Reported"
        )

        rows.append(
            f"""
            <tr>
                <td>
                    {escape_text(fact.label)}
                </td>
                <td class="ns-number">
                    {escape_text(value)}
                </td>
                <td class="ns-method">
                    {escape_text(method)}
                </td>
            </tr>
            """
        )

    st.html(
        f"""
        <div class="ns-paper ns-table-wrap ns-animate">
            <table class="ns-table">
                <thead>
                    <tr>
                        <th>Metric</th>
                        <th>FY2025</th>
                        <th>Method</th>
                    </tr>
                </thead>
                <tbody>
                    {"".join(rows)}
                </tbody>
            </table>
        </div>
        """
    )


def render_recommendation_summary(
    recommendation: Recommendation,
    *,
    title: str,
    compact: bool = False,
) -> None:
    claims = "".join(
        f"""
        <li>
            {escape_text(claim)}
        </li>
        """
        for claim
        in recommendation.supporting_claims
    )

    compact_class = (
        " compact"
        if compact
        else ""
    )

    st.html(
        f"""
        <article class="ns-recommendation{compact_class}">
            <div class="ns-recommendation-top">
                <div>
                    <div class="ns-record-label">
                        {escape_text(title)}
                    </div>
                    <div class="ns-recommendation-decision">
                        {escape_text(readable(recommendation.decision))}
                    </div>
                </div>

                <div class="ns-confidence">
                    <span>
                        Confidence
                    </span>
                    <strong>
                        {recommendation.confidence}
                    </strong>
                    <span>
                        / 100
                    </span>
                </div>
            </div>

            <div class="ns-recommendation-block">
                <div class="ns-record-label">
                    Thesis
                </div>
                <div class="ns-record-body">
                    {escape_text(recommendation.thesis)}
                </div>
            </div>

            <div class="ns-recommendation-block">
                <div class="ns-record-label">
                    Supporting claims
                </div>
                <ul class="ns-record-list">
                    {claims}
                </ul>
            </div>

            <div class="ns-recommendation-grid">
                <div>
                    <div class="ns-record-label">
                        Principal risk
                    </div>
                    <div class="ns-record-body">
                        {escape_text(recommendation.material_risk)}
                    </div>
                </div>

                <div>
                    <div class="ns-record-label">
                        Unresolved uncertainty
                    </div>
                    <div class="ns-record-body">
                        {escape_text(recommendation.unresolved_uncertainty)}
                    </div>
                </div>
            </div>
        </article>
        """
    )


def render_exchange(
    *,
    role: str,
    content: str,
    index: int | None = None,
) -> None:
    is_pm = (
        role == "assistant"
    )
    role_name = (
        "Portfolio Manager"
        if is_pm
        else "Analyst"
    )
    role_code = (
        "PM"
        if is_pm
        else "AN"
    )
    number = (
        f"{index:02d}"
        if index is not None
        else ""
    )

    st.html(
        f"""
        <div class="ns-exchange">
            <div class="ns-exchange-meta">
                <span class="ns-exchange-number">
                    {escape_text(number)}
                </span>
                <span class="ns-exchange-code">
                    {role_code}
                </span>
                <span>
                    {escape_text(role_name)}
                </span>
            </div>

            <div class="ns-exchange-text">
                {escape_text(content)}
            </div>
        </div>
        """
    )


def render_transcript() -> None:
    messages = (
        st.session_state.messages
    )

    if not messages:
        st.caption(
            "No completed committee exchanges yet."
        )
        return

    for index, message in enumerate(
        messages,
        start=1,
    ):
        render_exchange(
            role=message["role"],
            content=message["content"],
            index=index,
        )


def render_current_question(
    prompt: CommitteePrompt,
) -> None:
    st.html(
        f"""
        <section class="ns-question-panel">
            <div class="ns-question-label">
                CURRENT CHALLENGE
            </div>

            <div class="ns-question-role">
                PORTFOLIO MANAGER
            </div>

            <div class="ns-question-text">
                {escape_text(prompt.question)}
            </div>
        </section>
        """
    )
def badge_html(
    value: object,
) -> str:
    status = (
        enum_value(value)
        .lower()
    )

    if status in {
        "supported",
        "correct",
    }:
        style = "ns-green"
    elif status in {
        "incorrect",
        "contradicted",
        "unsupported",
    }:
        style = "ns-red"
    elif status in {
        "partially_supported",
        "not_verifiable",
        "unverifiable",
        "not_checkable",
    }:
        style = "ns-amber"
    else:
        style = "ns-neutral"

    return (
        f'<span class="ns-status {style}">'
        f"{escape_text(readable(value))}"
        "</span>"
    )


def _render_text_list(
    values: Iterable[str],
) -> str:
    return "".join(
        f"<li>{escape_text(value)}</li>"
        for value in values
    )


def render_latest_assessment() -> None:
    outcomes: list[
        TurnOutcome
    ] = (
        st.session_state
        .turn_outcomes
    )

    if not outcomes:
        return

    outcome = outcomes[-1]
    assessment = (
        outcome.llm_assessment
    )
    addressed = (
        "Yes"
        if assessment.question_addressed
        else "No"
    )

    st.html(
        f"""
        <section class="ns-assessment-summary ns-animate">
            <div class="ns-assessment-summary-head">
                <div>
                    <div class="ns-eyebrow">
                        LATEST COMMITTEE READOUT
                    </div>
                    <h2>
                        Previous response assessment
                    </h2>
                </div>
            </div>

            <div class="ns-score-grid">
                <div class="ns-score">
                    <span>
                        Evidence quality
                    </span>
                    <strong>
                        {assessment.evidence_quality_score}
                        <small>/ 4</small>
                    </strong>
                </div>

                <div class="ns-score">
                    <span>
                        Reasoning depth
                    </span>
                    <strong>
                        {assessment.reasoning_depth_score}
                        <small>/ 4</small>
                    </strong>
                </div>

                <div class="ns-score">
                    <span>
                        Question addressed
                    </span>
                    <strong>
                        {addressed}
                    </strong>
                </div>
            </div>
        </section>
        """
    )

    with st.container(
        key="committee_readout_expander",
    ):
        readout_expander = st.expander(
            "View detailed committee readout",
            expanded=False,
        )

    with readout_expander:
        if assessment.addressed_issue_ids:
            st.html(
                "".join(
                    (
                        '<span class="ns-status ns-blue">'
                        + escape_text(
                            issue.replace(
                                "_",
                                " ",
                            ).title()
                        )
                        + "</span>"
                    )
                    for issue
                    in assessment.addressed_issue_ids
                )
            )

        if assessment.claims:
            claim_rows = []

            for claim in (
                assessment.claims
            ):
                claim_text = getattr(
                    claim,
                    "claim",
                    getattr(
                        claim,
                        "claim_text",
                        "",
                    ),
                )
                explanation = getattr(
                    claim,
                    "explanation",
                    "",
                )

                claim_rows.append(
                    f"""
                    <div class="ns-claim-row">
                        <div class="ns-claim-status">
                            {badge_html(claim.status)}
                        </div>

                        <div>
                            <div class="ns-claim-text">
                                {escape_text(claim_text)}
                            </div>

                            <div class="ns-claim-explanation">
                                {escape_text(explanation)}
                            </div>
                        </div>
                    </div>
                    """
                )

            st.html(
                f"""
                <section class="ns-readout-section">
                    <div class="ns-record-label">
                        CLAIMS TESTED
                    </div>
                    {"".join(claim_rows)}
                </section>
                """
            )

        strengths = (
            _render_text_list(
                assessment.reasoning_strengths
            )
            if assessment.reasoning_strengths
            else "<li>No specific strengths recorded.</li>"
        )

        gaps = (
            _render_text_list(
                assessment.reasoning_gaps
            )
            if assessment.reasoning_gaps
            else "<li>No material gaps recorded.</li>"
        )

        st.html(
            f"""
            <section class="ns-assessment-columns">
                <div>
                    <div class="ns-record-label">
                        WHAT HELD UP
                    </div>
                    <ul class="ns-record-list">
                        {strengths}
                    </ul>
                </div>

                <div>
                    <div class="ns-record-label">
                        PRESSURE POINTS
                    </div>
                    <ul class="ns-record-list">
                        {gaps}
                    </ul>
                </div>
            </section>
            """
        )

        if outcome.numerical_results:
            numerical_rows = []

            for result in (
                outcome.numerical_results
            ):
                verified_value = ""

                if (
                    result.expected_value
                    is not None
                    and result.expected_unit
                    is not None
                ):
                    verified_value = (
                        f"""
                        <div class="ns-verify-value">
                            Verified value:
                            {result.expected_value:,.3f}
                            {escape_text(result.expected_unit)}
                        </div>
                        """
                    )

                numerical_rows.append(
                    f"""
                    <div class="ns-verification-row">
                        <div>
                            {badge_html(result.status)}
                        </div>

                        <div>
                            <div class="ns-claim-text">
                                {escape_text(result.claim_text)}
                            </div>

                            {verified_value}

                            <div class="ns-claim-explanation">
                                {escape_text(result.explanation)}
                            </div>
                        </div>
                    </div>
                    """
                )

            st.html(
                f"""
                <section class="ns-readout-section">
                    <div class="ns-record-label">
                        FINANCIAL VERIFICATION
                    </div>
                    {"".join(numerical_rows)}
                </section>
                """
            )
def _evidence_takeaway(
    text: str,
    *,
    max_chars: int = 225,
) -> str:
    """Return a clean extractive preview without cutting words."""

    cleaned = " ".join(
        text.split()
    ).strip()

    if not cleaned:
        return (
            "No passage text is available "
            "for this evidence item."
        )

    sentences = [
        sentence.strip()
        for sentence in re.split(
            r"(?<=[.!?])\s+",
            cleaned,
        )
        if sentence.strip()
    ]

    if (
        len(sentences) > 1
        and sentences[0]
        and re.match(
            r"""^[("'[\s]*[a-z]""",
            sentences[0],
        )
    ):
        cleaned = " ".join(
            sentences[1:]
        )

    return textwrap.shorten(
        cleaned,
        width=max_chars,
        placeholder="…",
        break_long_words=False,
        break_on_hyphens=False,
    )


def _trim_to_first_complete_sentence(
    text: str,
) -> str:
    """
    Drop a leading partial sentence when a retrieved chunk begins
    inside an earlier sentence.

    If the chunk already appears to begin at a sentence boundary,
    preserve it unchanged. Otherwise discard text through the first
    sentence-ending punctuation and begin with the next sentence.
    """

    stripped = text.lstrip()

    if not stripped:
        return ""

    opening_trimmed = stripped.lstrip(
        '"\'([{ '
    )

    if not opening_trimmed:
        return stripped

    first_character = opening_trimmed[0]

    begins_mid_sentence = (
        first_character.islower()
        or first_character in ",;:)]}"
    )

    if not begins_mid_sentence:
        return stripped

    boundary = re.search(
        r"[.!?](?:[\"')\]]*)\s+",
        stripped,
    )

    if boundary is None:
        return ""

    trimmed = stripped[
        boundary.end():
    ].lstrip()

    return trimmed


def _full_passage_html(
    text: str,
) -> str:
    stripped = _trim_to_first_complete_sentence(
        text
    ).strip()

    if not stripped:
        return (
            '<div class="ns-full-passage-empty">'
            "No complete sentence is available in this evidence passage."
            "</div>"
        )

    raw_paragraphs = [
        paragraph.strip()
        for paragraph in re.split(
            r"\n\s*\n+",
            stripped,
        )
        if paragraph.strip()
    ]

    if not raw_paragraphs:
        raw_paragraphs = [
            stripped
        ]

    paragraphs = [
        " ".join(
            paragraph.split()
        )
        for paragraph in raw_paragraphs
    ]

    return "".join(
        (
            '<p class="ns-full-passage-paragraph">'
            f"{escape_text(paragraph)}"
            "</p>"
        )
        for paragraph in paragraphs
    )


def _render_full_passage(
    *,
    digest: str,
    item_code: object,
    rank: object,
    section_label: str,
    text: str,
    chunk_id: object,
) -> None:
    with st.container(
        key=f"source_passage_{digest}"
    ):
        st.html(
            f"""
            <section class="ns-full-passage-panel">
                <div class="ns-full-passage-meta">
                    <span>
                        ITEM {escape_text(item_code)}
                    </span>
                    <span>
                        RANK {escape_text(rank)}
                    </span>
                </div>

                <div class="ns-full-passage-title">
                    Full retrieved passage
                </div>

                <div class="ns-full-passage-section">
                    {escape_text(section_label)}
                </div>

                <div class="ns-full-passage-scroll">
                    {_full_passage_html(text)}
                </div>

                <div class="ns-full-passage-id">
                    {escape_text(chunk_id)}
                </div>
            </section>
            """
        )


def render_source_material(
    results,
    *,
    empty_message: str,
) -> None:
    if not results:
        st.html(
            f"""
            <div class="ns-source-empty">
                {escape_text(empty_message)}
            </div>
            """
        )
        return

    for row_start in range(
        0,
        len(results),
        4,
    ):
        row = results[
            row_start:
            row_start + 4
        ]

        columns = st.columns(
            len(row),
            gap="small",
        )

        open_passages: list[
            dict[str, object]
        ] = []

        for offset, result in enumerate(
            row
        ):
            chunk = result.chunk

            item_code = getattr(
                chunk,
                "item_code",
                "Source",
            )
            section_title = getattr(
                chunk,
                "section_title",
                "",
            )
            text = getattr(
                chunk,
                "text",
                "",
            )
            chunk_id = getattr(
                chunk,
                "chunk_id",
                "",
            )
            rank = getattr(
                result,
                "rank",
                "?",
            )

            takeaway = _evidence_takeaway(
                text
            )

            digest = hashlib.sha1(
                (
                    f"{chunk_id}|{rank}"
                ).encode(
                    "utf-8"
                )
            ).hexdigest()[:10]

            section_label = (
                section_title.strip()
                if section_title.strip()
                else "Filing excerpt"
            )

            open_key = (
                f"source_passage_open_{digest}"
            )

            is_open = bool(
                st.session_state.get(
                    open_key,
                    False,
                )
            )

            with columns[offset]:
                with st.container(
                    key=f"source_tile_{digest}"
                ):
                    st.html(
                        f"""
                        <article class="ns-source-tile-content">
                            <div class="ns-source-tile-top">
                                <span>
                                    ITEM {escape_text(item_code)}
                                </span>
                                <span>
                                    RANK {escape_text(rank)}
                                </span>
                            </div>

                            <div class="ns-source-section">
                                {escape_text(section_label)}
                            </div>

                            <div class="ns-source-takeaway-label">
                                EVIDENCE TAKEAWAY
                            </div>

                            <div class="ns-source-tile-text">
                                {escape_text(takeaway)}
                            </div>

                            <div class="ns-source-tile-id">
                                {escape_text(chunk_id)}
                            </div>
                        </article>
                        """
                    )

                    if st.button(
                        (
                            "Hide full passage"
                            if is_open
                            else "View full passage"
                        ),
                        key=(
                            f"source_passage_button_{digest}"
                        ),
                        use_container_width=True,
                    ):
                        st.session_state[
                            open_key
                        ] = not is_open
                        st.rerun()

            if is_open:
                open_passages.append(
                    {
                        "digest": digest,
                        "item_code": item_code,
                        "rank": rank,
                        "section_label": section_label,
                        "text": text,
                        "chunk_id": chunk_id,
                    }
                )

        # Full passages deliberately render after the card row.
        # They occupy normal document flow, so opening one pushes
        # all following content down rather than overlaying it.
        for passage in open_passages:
            _render_full_passage(
                digest=str(
                    passage["digest"]
                ),
                item_code=passage[
                    "item_code"
                ],
                rank=passage[
                    "rank"
                ],
                section_label=str(
                    passage[
                        "section_label"
                    ]
                ),
                text=str(
                    passage["text"]
                ),
                chunk_id=passage[
                    "chunk_id"
                ],
            )
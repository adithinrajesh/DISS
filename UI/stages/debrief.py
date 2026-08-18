from __future__ import annotations

import streamlit as st

from UI.components import (
    escape_text,
    readable,
    render_section_header,
)
from UI.shell import (
    render_page_intro,
)


def reset_simulation() -> None:
    keys = [
        "ui_stage",
        "ui_furthest_stage_index",
        "northstar_stage_navigation",
        "simulation_state",
        "current_prompt",
        "messages",
        "turn_outcomes",
        "debrief",
        "session_path",
        "debrief_path",
        "committee_processing",
        "committee_pending_answer",
        "committee_processing_error",
        "committee_response_input",
    ]

    for key in keys:
        st.session_state.pop(
            key,
            None,
        )

    st.session_state.ui_stage = (
        "briefing"
    )


def _render_issue_diagnostics(
    issue_results,
) -> None:
    rows = []

    for issue in issue_results:
        issue_name = readable(
            getattr(
                issue,
                "issue_id",
                "",
            )
        )
        coverage = getattr(
            issue,
            "coverage_score",
            0,
        )
        reasoning = getattr(
            issue,
            "reasoning_score",
            0,
        )
        evidence = len(
            getattr(
                issue,
                "evidence_ids",
                [],
            )
        )
        unsupported = len(
            getattr(
                issue,
                "unsupported_claims",
                [],
            )
        )
        contradictions = len(
            getattr(
                issue,
                "contradictions",
                [],
            )
        )
        numeric = len(
            getattr(
                issue,
                "numerical_errors",
                [],
            )
        )

        rows.append(
            f"""
            <tr>
                <td>
                    {escape_text(issue_name)}
                </td>
                <td>{coverage} / 4</td>
                <td>{reasoning} / 4</td>
                <td>{evidence}</td>
                <td>{unsupported}</td>
                <td>{contradictions}</td>
                <td>{numeric}</td>
            </tr>
            """
        )

    st.html(
        f"""
        <div class="ns-paper ns-table-wrap">
            <table class="ns-table ns-diagnostic-table">
                <thead>
                    <tr>
                        <th>Issue</th>
                        <th>Coverage</th>
                        <th>Reasoning</th>
                        <th>Evidence</th>
                        <th>Unsupported</th>
                        <th>Contradictions</th>
                        <th>Numeric errors</th>
                    </tr>
                </thead>
                <tbody>
                    {"".join(rows)}
                </tbody>
            </table>
        </div>
        """
    )


def _render_findings(
    *,
    unsupported,
    contradicted,
    numerical_errors,
    evidence_ids,
) -> None:
    unsupported_html = (
        "".join(
            f"<li>{escape_text(item)}</li>"
            for item in unsupported
        )
        if unsupported
        else "<li>None recorded.</li>"
    )
    contradicted_html = (
        "".join(
            f"<li>{escape_text(item)}</li>"
            for item in contradicted
        )
        if contradicted
        else "<li>None recorded.</li>"
    )
    numeric_html = (
        "".join(
            f"<li>{escape_text(item)}</li>"
            for item in numerical_errors
        )
        if numerical_errors
        else (
            "<li>No deterministic numerical "
            "errors recorded.</li>"
        )
    )

    st.html(
        f"""
        <div class="ns-findings-grid">
            <section class="ns-finding">
                <div class="ns-record-label">
                    Unsupported claims
                </div>
                <ul class="ns-record-list">
                    {unsupported_html}
                </ul>
            </section>

            <section class="ns-finding">
                <div class="ns-record-label">
                    Contradicted claims
                </div>
                <ul class="ns-record-list">
                    {contradicted_html}
                </ul>
            </section>

            <section class="ns-finding">
                <div class="ns-record-label">
                    Financial verification
                </div>
                <ul class="ns-record-list">
                    {numeric_html}
                </ul>
            </section>

            <section class="ns-finding">
                <div class="ns-record-label">
                    Evidence footprint
                </div>
                <div class="ns-evidence-count">
                    {len(set(evidence_ids))}
                </div>
                <div class="ns-finding-caption">
                    unique evidence references
                </div>
            </section>
        </div>
        """
    )


def _claims_html(
    claims,
) -> str:
    if not claims:
        return (
            '<div class="ns-comparison-empty">'
            'No supporting claims recorded.'
            '</div>'
        )

    return (
        '<ul class="ns-comparison-list">'
        + "".join(
            f"<li>{escape_text(claim)}</li>"
            for claim in claims
        )
        + "</ul>"
    )


def _render_recommendation_comparison(
    *,
    initial,
    final,
) -> None:
    confidence_change = (
        final.confidence
        - initial.confidence
    )
    change_sign = (
        "+"
        if confidence_change > 0
        else ""
    )

    initial_claims = _claims_html(
        initial.supporting_claims
    )
    final_claims = _claims_html(
        final.supporting_claims
    )

    st.html(
        f"""
        <section class="ns-comparison">
            <div class="ns-comparison-context">
                <span>
                    Recommendation path
                </span>
                <strong>
                    {escape_text(readable(initial.decision))}
                </strong>
                <span>
                    to
                </span>
                <strong>
                    {escape_text(readable(final.decision))}
                </strong>
                <span class="ns-comparison-change">
                    Confidence {change_sign}{confidence_change}
                </span>
            </div>

            <div class="ns-comparison-head">
                <div class="ns-comparison-axis">
                    Position
                </div>

                <div class="ns-comparison-state initial">
                    <div class="ns-comparison-kicker">
                        INITIAL VIEW
                    </div>
                    <div class="ns-comparison-decision">
                        {escape_text(readable(initial.decision))}
                    </div>
                    <div class="ns-confidence-line">
                        <strong>{initial.confidence}</strong>
                        <span>/ 100 confidence</span>
                    </div>
                    <div class="ns-confidence-track">
                        <span style="width: {initial.confidence}%;"></span>
                    </div>
                </div>

                <div class="ns-comparison-state revised">
                    <div class="ns-comparison-kicker">
                        REVISED VIEW
                    </div>
                    <div class="ns-comparison-decision">
                        {escape_text(readable(final.decision))}
                    </div>
                    <div class="ns-confidence-line">
                        <strong>{final.confidence}</strong>
                        <span>/ 100 confidence</span>
                    </div>
                    <div class="ns-confidence-track">
                        <span style="width: {final.confidence}%;"></span>
                    </div>
                </div>
            </div>

            <div class="ns-comparison-row">
                <div class="ns-comparison-row-label">
                    Thesis
                </div>
                <div class="ns-comparison-cell">
                    {escape_text(initial.thesis)}
                </div>
                <div class="ns-comparison-cell">
                    {escape_text(final.thesis)}
                </div>
            </div>

            <div class="ns-comparison-row">
                <div class="ns-comparison-row-label">
                    Supporting claims
                </div>
                <div class="ns-comparison-cell">
                    {initial_claims}
                </div>
                <div class="ns-comparison-cell">
                    {final_claims}
                </div>
            </div>

            <div class="ns-comparison-row">
                <div class="ns-comparison-row-label">
                    Principal risk
                </div>
                <div class="ns-comparison-cell">
                    {escape_text(initial.material_risk)}
                </div>
                <div class="ns-comparison-cell">
                    {escape_text(final.material_risk)}
                </div>
            </div>

            <div class="ns-comparison-row">
                <div class="ns-comparison-row-label">
                    Unresolved uncertainty
                </div>
                <div class="ns-comparison-cell">
                    {escape_text(initial.unresolved_uncertainty)}
                </div>
                <div class="ns-comparison-cell">
                    {escape_text(final.unresolved_uncertainty)}
                </div>
            </div>
        </section>
        """
    )


def render_debrief() -> None:
    state = (
        st.session_state
        .simulation_state
    )
    debrief = (
        st.session_state
        .debrief
    )

    if (
        state is None
        or debrief is None
    ):
        st.error(
            "No completed simulation debrief "
            "was found."
        )
        return

    initial = (
        state.initial_recommendation
    )
    final = (
        state.final_recommendation
    )

    initial_decision = readable(
        initial.decision
    )
    final_decision = readable(
        final.decision
    )

    confidence_change = (
        final.confidence
        - initial.confidence
    )
    change_sign = (
        "+"
        if confidence_change > 0
        else ""
    )

    render_page_intro(
        eyebrow="Debrief",
        title="What changed, and why.",
        copy=(
            "A structured record of what survived "
            "scrutiny, what changed and where material "
            "uncertainty remains."
        ),
    )

    st.html(
        f"""
        <div class="ns-decision-grid">
            <div class="ns-decision-cell">
                <span>
                    Initial decision
                </span>
                <strong>
                    {escape_text(initial_decision)}
                </strong>
            </div>

            <div class="ns-decision-cell">
                <span>
                    Revised decision
                </span>
                <strong>
                    {escape_text(final_decision)}
                </strong>
            </div>

            <div class="ns-decision-cell">
                <span>
                    Confidence change
                </span>
                <strong>
                    {initial.confidence}
                    <small>to</small>
                    {final.confidence}
                </strong>
                <em>
                    {change_sign}{confidence_change}
                    points
                </em>
            </div>
        </div>
        """
    )

    issue_results = getattr(
        debrief,
        "issue_results",
        [],
    )

    if issue_results:
        render_section_header(
            eyebrow="Issue diagnostics",
            title="Where the case was tested.",
            copy=(
                "Coverage, reasoning, evidence use and "
                "recorded errors by material issue."
            ),
        )

        _render_issue_diagnostics(
            issue_results
        )

    unsupported = getattr(
        debrief,
        "unsupported_claims",
        [],
    )
    contradicted = getattr(
        debrief,
        "contradicted_claims",
        [],
    )
    numerical_errors = getattr(
        debrief,
        "numerical_errors",
        [],
    )
    evidence_ids = getattr(
        debrief,
        "evidence_ids",
        [],
    )

    render_section_header(
        eyebrow="Research record",
        title="What remains after scrutiny.",
    )

    _render_findings(
        unsupported=unsupported,
        contradicted=contradicted,
        numerical_errors=numerical_errors,
        evidence_ids=evidence_ids,
    )

    render_section_header(
        eyebrow="Recommendation comparison",
        title="Opening view and revised view.",
        copy=(
            "Each row aligns the opening position with "
            "the recommendation recorded after committee scrutiny."
        ),
    )

    _render_recommendation_comparison(
        initial=initial,
        final=final,
    )

    st.write("")

    if st.button(
        "Start a new committee",
        type="primary",
    ):
        reset_simulation()
        st.rerun()
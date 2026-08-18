from __future__ import annotations

import streamlit as st

from UI.components import (
    render_case_metadata,
    render_material_issues,
    render_structured_facts,
)
from UI.risk_signal import (
    render_quantitative_risk_signal,
)


def render_briefing(
    backend,
) -> None:
    st.html(
        """
        <section class="ns-home-header ns-animate">
            <div class="ns-home-type">
                TRAINING ENVIRONMENT
            </div>

            <h1>
                Investment Committee Training
            </h1>

            <div class="ns-home-product">
                Northstar
            </div>

            <p>
                Review the case materials, record an initial
                investment view, defend it under committee
                challenge, then revise your recommendation
                and review the debrief.
            </p>
        </section>
        """
    )

    st.html(
        f"""
        <section class="ns-case-overview ns-animate">
            <div class="ns-overview-item">
                <span>Company</span>
                <strong>
                    {backend.case.company_name}
                </strong>
            </div>

            <div class="ns-overview-item">
                <span>Filing</span>
                <strong>
                    FY2025 10-K
                </strong>
            </div>

            <div class="ns-overview-item">
                <span>Material issues</span>
                <strong>
                    {len(backend.case.material_issues)}
                </strong>
            </div>

            <div class="ns-overview-item">
                <span>Committee limit</span>
                <strong>
                    {backend.case.maximum_questions}
                    questions
                </strong>
            </div>
        </section>
        """
    )

    st.html(
        """
        <section class="ns-content-section">
            <div class="ns-section-head">
                <div>
                    <div class="ns-section-label">
                        CASE FOCUS
                    </div>
                    <h2>
                        Material issues
                    </h2>
                </div>

                <p>
                    These are the issues the committee may
                    test during the session.
                </p>
            </div>
        </section>
        """
    )

    render_material_issues(
        backend.case
    )

    st.html(
        """
        <section class="ns-content-section">
            <div class="ns-section-head">
                <div>
                    <div class="ns-section-label">
                        FINANCIAL SNAPSHOT
                    </div>
                    <h2>
                        Structured filing facts
                    </h2>
                </div>

                <p>
                    These values are frozen for the case and
                    used by the numerical verification layer.
                </p>
            </div>
        </section>
        """
    )

    render_structured_facts(
        backend.fact_set
    )

    render_quantitative_risk_signal(
        backend
    )

    st.html(
        """
        <section class="ns-content-section">
            <div class="ns-section-head">
                <div>
                    <div class="ns-section-label">
                        CASE PARAMETERS
                    </div>
                    <h2>
                        Research boundaries
                    </h2>
                </div>

                <p>
                    The simulation operates inside a fixed
                    information cut-off and decision context.
                </p>
            </div>
        </section>
        """
    )

    render_case_metadata(
        backend
    )

    st.html(
        """
        <div class="ns-briefing-action-copy">
            When you are ready, record the recommendation
            you would take into the committee.
        </div>
        """
    )

    if st.button(
        "Start initial view",
        type="primary",
        key="start_initial_view",
    ):
        st.session_state.ui_stage = (
            "initial"
        )
        st.rerun()
from __future__ import annotations

import streamlit as st
from pydantic import ValidationError

from investment_sim.simulation.state_engine import (
    begin_initial_recommendation,
    create_session,
    submit_initial_recommendation,
)

from UI.components import (
    decision_options,
    readable,
    recommendation_from_form,
    render_recommendation_summary,
)
from UI.shell import (
    render_page_intro,
)


def _render_guidance() -> None:
    st.html(
        """
        <aside class="ns-guidance">
            <div class="ns-eyebrow">
                BEFORE SUBMITTING
            </div>

            <h3>
                Opening recommendation checklist
            </h3>

            <div class="ns-guidance-row">
                <span>01</span>
                <div>
                    <strong>Decision</strong>
                    <p>
                        Choose one permitted recommendation.
                    </p>
                </div>
            </div>

            <div class="ns-guidance-row">
                <span>02</span>
                <div>
                    <strong>Evidence</strong>
                    <p>
                        Use specific filing facts where possible.
                    </p>
                </div>
            </div>

            <div class="ns-guidance-row">
                <span>03</span>
                <div>
                    <strong>Reasoning</strong>
                    <p>
                        Explain why the evidence matters.
                    </p>
                </div>
            </div>

            <div class="ns-guidance-row">
                <span>04</span>
                <div>
                    <strong>Risk</strong>
                    <p>
                        State what could change the recommendation.
                    </p>
                </div>
            </div>
        </aside>
        """
    )


def _has_claim(
    text: str,
) -> bool:
    return any(
        line.strip()
        for line in text.splitlines()
    )


def render_initial_recommendation(
    backend,
) -> None:
    state = st.session_state.get(
        "simulation_state"
    )

    if (
        state is not None
        and getattr(
            state,
            "initial_recommendation",
            None,
        ) is not None
    ):
        render_page_intro(
            eyebrow="INITIAL VIEW",
            title="Opening recommendation",
            copy=(
                "This is the recommendation recorded before "
                "the committee began."
            ),
        )

        with st.container(
            key="initial_review_surface"
        ):
            render_recommendation_summary(
                state.initial_recommendation,
                title="Recorded initial view",
            )

        return

    render_page_intro(
        eyebrow="INITIAL VIEW",
        title="Record the opening recommendation",
        copy=(
            "Choose a decision, state the core thesis, "
            "identify the supporting claims, and record "
            "the principal risk and unresolved uncertainty."
        ),
    )

    left, right = st.columns(
        [1.55, 0.72],
        gap="large",
    )

    with left:
        with st.container(
            key="initial_form_surface"
        ):
            st.html(
                """
                <div class="ns-form-section-title">
                    Investment decision
                </div>
                <div class="ns-form-helper">
                    Select one permitted committee recommendation.
                </div>
                """
            )

            decision = st.radio(
                "Investment decision",
                options=(
                    decision_options()
                ),
                index=None,
                format_func=readable,
                label_visibility="collapsed",
                key="initial_decision_input",
            )

            thesis = st.text_area(
                "Core thesis",
                height=145,
                placeholder=(
                    "State the central investment argument "
                    "and why it is decision-relevant."
                ),
                key="initial_thesis_input",
            )

            supporting_claims = (
                st.text_area(
                    "Supporting claims",
                    height=145,
                    placeholder=(
                        "Enter one supporting claim per line."
                    ),
                    key=(
                        "initial_supporting_claims_input"
                    ),
                )
            )

            material_risk = st.text_area(
                "Principal risk",
                height=120,
                placeholder=(
                    "What could materially weaken "
                    "or invalidate the thesis?"
                ),
                key="initial_risk_input",
            )

            unresolved_uncertainty = (
                st.text_area(
                    "Unresolved uncertainty",
                    height=120,
                    placeholder=(
                        "What important question "
                        "remains unanswered?"
                    ),
                    key=(
                        "initial_uncertainty_input"
                    ),
                )
            )

            confidence = st.slider(
                "Confidence",
                min_value=0,
                max_value=100,
                value=65,
                key="initial_confidence_input",
            )

            can_submit = all(
                [
                    decision is not None,
                    len(
                        thesis.strip()
                    ) >= 20,
                    _has_claim(
                        supporting_claims
                    ),
                    len(
                        material_risk.strip()
                    ) >= 10,
                    len(
                        unresolved_uncertainty.strip()
                    ) >= 10,
                ]
            )

            if not can_submit:
                st.caption(
                    "Complete all recommendation fields "
                    "to enable submission."
                )

            submitted = st.button(
                "Submit initial view",
                type="primary",
                disabled=(
                    not can_submit
                ),
                key=(
                    "submit_initial_view"
                ),
            )

    with right:
        with st.container(
            key="initial_guidance_surface"
        ):
            _render_guidance()

    if submitted:
        try:
            recommendation = (
                recommendation_from_form(
                    decision=decision,
                    thesis=thesis,
                    supporting_claims_text=(
                        supporting_claims
                    ),
                    material_risk=(
                        material_risk
                    ),
                    unresolved_uncertainty=(
                        unresolved_uncertainty
                    ),
                    confidence=confidence,
                )
            )

            state = create_session(
                backend.case
            )

            begin_initial_recommendation(
                state
            )

            submit_initial_recommendation(
                state,
                recommendation,
            )

            current_prompt = (
                backend.orchestrator
                .opening_prompt(
                    state
                )
            )

        except (
            ValidationError,
            ValueError,
        ) as error:
            st.error(
                "The recommendation does not satisfy "
                "the required structure."
            )

            with st.expander(
                "Technical details"
            ):
                st.code(
                    str(error)
                )

            return

        st.session_state.simulation_state = (
            state
        )
        st.session_state.current_prompt = (
            current_prompt
        )
        st.session_state.messages = []
        st.session_state.turn_outcomes = []
        st.session_state.ui_stage = (
            "committee"
        )

        st.rerun()
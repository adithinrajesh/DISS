from __future__ import annotations

from pathlib import Path

import streamlit as st
from pydantic import ValidationError

from investment_sim.simulation.debrief import (
    build_simulation_debrief,
)
from investment_sim.simulation.state_engine import (
    submit_final_recommendation,
)

from UI.components import (
    decision_options,
    enum_value,
    readable,
    recommendation_from_form,
    render_current_question,
    render_recommendation_summary,
)
from UI.shell import (
    render_page_intro,
)


def save_completed_session(
    *,
    backend,
    state,
    debrief,
) -> tuple[Path, Path]:
    output_directory = (
        backend.settings.project_root
        / "evaluation"
        / "sessions"
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    session_path = (
        output_directory
        / f"{state.session_id}.json"
    )
    debrief_path = (
        output_directory
        / (
            f"{state.session_id}"
            ".debrief.json"
        )
    )

    session_path.write_text(
        state.model_dump_json(
            indent=2
        ),
        encoding="utf-8",
    )

    debrief_path.write_text(
        debrief.model_dump_json(
            indent=2
        ),
        encoding="utf-8",
    )

    return (
        session_path,
        debrief_path,
    )


def _has_claim(
    text: str,
) -> bool:
    return any(
        line.strip()
        for line in text.splitlines()
    )


def render_final_recommendation(
    backend,
) -> None:
    state = (
        st.session_state
        .simulation_state
    )

    if state is None:
        st.error(
            "No active simulation was found."
        )
        return

    if (
        getattr(
            state,
            "final_recommendation",
            None,
        )
        is not None
    ):
        render_page_intro(
            eyebrow="REVISED VIEW",
            title="Recorded revised recommendation",
            copy=(
                "This is the recommendation committed "
                "after the committee process."
            ),
        )

        with st.container(
            key="final_review_surface"
        ):
            render_recommendation_summary(
                state.final_recommendation,
                title="Recorded revised view",
            )

        return

    prompt = (
        st.session_state
        .current_prompt
    )
    initial = (
        state.initial_recommendation
    )

    render_page_intro(
        eyebrow="REVISED VIEW",
        title="Revise the recommendation",
        copy=(
            "Update the investment view using the evidence, "
            "challenges and financial checks raised during "
            "the committee."
        ),
    )

    left, right = st.columns(
        [1.48, 0.82],
        gap="large",
    )

    with left:
        with st.container(
            key="final_form_surface"
        ):
            render_current_question(
                prompt
            )

            options = (
                decision_options()
            )
            initial_decision = (
                enum_value(
                    initial.decision
                )
            )

            try:
                decision_index = (
                    options.index(
                        initial_decision
                    )
                )
            except ValueError:
                decision_index = 0

            st.html(
                """
                <div class="ns-form-section-title">
                    Final investment decision
                </div>
                <div class="ns-form-helper">
                    Select one permitted committee recommendation.
                </div>
                """
            )

            decision = st.radio(
                "Final investment decision",
                options=options,
                index=decision_index,
                format_func=readable,
                label_visibility="collapsed",
                key="final_decision_input",
            )

            thesis = st.text_area(
                "Final thesis",
                value=initial.thesis,
                height=145,
                key="final_thesis_input",
            )

            supporting_claims = (
                st.text_area(
                    "Supporting claims",
                    value="\n".join(
                        initial.supporting_claims
                    ),
                    height=145,
                    help=(
                        "One supporting claim per line."
                    ),
                    key=(
                        "final_supporting_claims_input"
                    ),
                )
            )

            material_risk = st.text_area(
                "Principal remaining risk",
                value=initial.material_risk,
                height=120,
                key="final_risk_input",
            )

            unresolved_uncertainty = (
                st.text_area(
                    "Remaining uncertainty",
                    value=(
                        initial
                        .unresolved_uncertainty
                    ),
                    height=120,
                    key=(
                        "final_uncertainty_input"
                    ),
                )
            )

            confidence = st.slider(
                "Final confidence",
                min_value=0,
                max_value=100,
                value=(
                    initial.confidence
                ),
                key=(
                    "final_confidence_input"
                ),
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
                "Commit revised view",
                type="primary",
                disabled=(
                    not can_submit
                ),
                key=(
                    "submit_revised_view"
                ),
            )

    with right:
        with st.container(
            key="final_reference_surface"
        ):
            st.html(
                """
                <div class="ns-eyebrow">
                    BEFORE THE ROOM
                </div>
                <h3 class="ns-side-title">
                    Initial position
                </h3>
                <p class="ns-side-copy">
                    Use the opening recommendation as a
                    reference. Change the view only where
                    the committee evidence warrants it.
                </p>
                """
            )

            render_recommendation_summary(
                initial,
                title="Initial view",
                compact=True,
            )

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

            working_state = (
                state.model_copy(
                    deep=True
                )
            )

            submit_final_recommendation(
                working_state,
                recommendation,
            )

            debrief = (
                build_simulation_debrief(
                    working_state
                )
            )

            (
                session_path,
                debrief_path,
            ) = save_completed_session(
                backend=backend,
                state=working_state,
                debrief=debrief,
            )

        except (
            ValidationError,
            ValueError,
        ) as error:
            st.error(
                "The revised recommendation "
                "could not be submitted."
            )

            with st.expander(
                "Technical details"
            ):
                st.code(
                    str(error)
                )

            return

        st.session_state.simulation_state = (
            working_state
        )
        st.session_state.debrief = (
            debrief
        )
        st.session_state.session_path = (
            session_path
        )
        st.session_state.debrief_path = (
            debrief_path
        )
        st.session_state.ui_stage = (
            "debrief"
        )

        st.rerun()
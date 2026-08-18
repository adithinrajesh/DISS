from __future__ import annotations

import re

import streamlit as st
import streamlit.components.v1 as components

from investment_sim.schemas import (
    NextAction,
)
from investment_sim.simulation.orchestrator import (
    CommitteePrompt,
)

from UI.components import (
    escape_text,
    render_current_question,
    render_latest_assessment,
    render_source_material,
    render_transcript,
)


def _initialise_committee_ui_state() -> None:
    defaults = {
        "committee_processing": False,
        "committee_pending_answer": "",
        "committee_processing_error": "",
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _scroll_to_top() -> None:
    components.html(
        """
        <script>
        try {
            const parentWindow = window.parent;
            parentWindow.scrollTo(0, 0);

            const main = parentWindow.document.querySelector(
                '[data-testid="stMain"]'
            );

            if (main) {
                main.scrollTop = 0;
            }
        } catch (error) {
        }
        </script>
        """,
        height=0,
        width=0,
    )


def process_committee_answer(
    *,
    backend,
    learner_answer: str,
) -> None:
    state = (
        st.session_state
        .simulation_state
    )
    current_prompt = (
        st.session_state
        .current_prompt
    )

    message_count = len(
        st.session_state.messages
    )

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": current_prompt.question,
        }
    )

    st.session_state.messages.append(
        {
            "role": "user",
            "content": learner_answer,
        }
    )

    working_state = state.model_copy(
        deep=True
    )

    try:
        outcome = (
            backend.orchestrator
            .process_answer(
                state=working_state,
                current_prompt=current_prompt,
                learner_answer=learner_answer,
            )
        )

    except Exception:
        del (
            st.session_state.messages[
                message_count:
            ]
        )
        raise

    st.session_state.simulation_state = (
        outcome.state
    )
    st.session_state.turn_outcomes.append(
        outcome
    )
    st.session_state.current_prompt = (
        outcome.next_prompt
    )

    if (
        outcome.next_prompt.action
        == NextAction.REQUEST_FINAL_RECOMMENDATION
    ):
        st.session_state.ui_stage = (
            "final"
        )


def _render_committee_header(
    state,
) -> None:
    current_number = (
        state.turn_number + 1
    )

    st.html(
        f"""
        <header class="ns-committee-header">
            <div>
                <div class="ns-eyebrow">
                    COMMITTEE
                </div>

                <h1>
                    Investment Committee
                </h1>

                <p>
                    Defend the current recommendation using
                    filing evidence and decision-relevant reasoning.
                </p>
            </div>

            <div class="ns-turn-counter">
                <span>
                    Question
                </span>
                <strong>
                    {current_number:02d}
                    <small>
                        / {state.maximum_questions:02d}
                    </small>
                </strong>
            </div>
        </header>
        """
    )


def _render_source_section(
    results,
    *,
    empty_message: str,
) -> None:
    st.html(
        """
        <section class="ns-source-section-head">
            <div>
                <div class="ns-eyebrow">
                    EVIDENCE
                </div>
                <h2>
                    Source material
                </h2>
            </div>

            <p>
                Retrieved filing evidence for the current
                committee challenge.
            </p>
        </section>
        """
    )

    render_source_material(
        results,
        empty_message=empty_message,
    )


def _format_submitted_answer(
    pending_answer: str,
) -> str:
    paragraphs = [
        " ".join(
            paragraph.split()
        )
        for paragraph in re.split(
            r"\n+",
            pending_answer.strip(),
        )
        if paragraph.strip()
    ]

    if not paragraphs:
        return ""

    return "".join(
        (
            '<div class="ns-submitted-paragraph">'
            f"{escape_text(paragraph)}"
            "</div>"
        )
        for paragraph in paragraphs
    )


def _render_processing_state(
    pending_answer: str,
) -> None:
    _scroll_to_top()

    submitted_html = _format_submitted_answer(
        pending_answer
    )

    st.html(
        f"""
        <section class="ns-processing">
            <div class="ns-processing-label">
                ASSESSING RESPONSE
            </div>

            <h2>
                Reviewing evidence and financial claims
            </h2>

            <p>
                Northstar is checking the submitted answer
                against retrieved filing evidence, reasoning
                criteria and deterministic financial verification.
            </p>

            <div class="ns-processing-rule"></div>
        </section>

        <section class="ns-submitted-answer">
            <div class="ns-record-label">
                SUBMITTED ANSWER
            </div>

            <div class="ns-submitted-answer-body">
                {submitted_html}
            </div>
        </section>
        """
    )


def _render_processing_error(
    *,
    error_text: str,
    pending_answer: str,
) -> None:
    st.html(
        """
        <section class="ns-processing-error">
            <div class="ns-processing-label">
                REVIEW INTERRUPTED
            </div>

            <h2>
                The response was not consumed
            </h2>

            <p>
                The committee turn has not advanced.
                Retry the assessment or return to the
                response editor.
            </p>
        </section>
        """
    )

    left, middle, _ = st.columns(
        [0.9, 0.9, 3.2],
        gap="small",
    )

    with left:
        if st.button(
            "Retry assessment",
            type="primary",
            key="retry_assessment",
        ):
            st.session_state[
                "committee_processing_error"
            ] = ""
            st.session_state[
                "committee_processing"
            ] = True
            st.rerun()

    with middle:
        if st.button(
            "Edit response",
            key="edit_response",
        ):
            st.session_state[
                "committee_response_input"
            ] = pending_answer
            st.session_state[
                "committee_processing_error"
            ] = ""
            st.session_state[
                "committee_pending_answer"
            ] = ""
            st.rerun()

    with st.expander(
        "Technical details"
    ):
        st.code(
            error_text
        )


def _render_committee_record() -> None:
    messages = (
        st.session_state.messages
    )
    completed_turns = (
        len(messages) // 2
    )

    with st.expander(
        (
            "Committee record"
            f" · {completed_turns} completed"
        ),
        expanded=False,
    ):
        render_transcript()


def render_committee(
    backend,
) -> None:
    _initialise_committee_ui_state()

    state = (
        st.session_state
        .simulation_state
    )
    current_prompt: CommitteePrompt = (
        st.session_state
        .current_prompt
    )

    if (
        state is None
        or current_prompt is None
    ):
        st.error(
            "The committee session is not active. "
            "Return to Initial View and begin a session."
        )
        return

    _render_committee_header(
        state
    )

    processing = (
        st.session_state
        .committee_processing
    )
    pending_answer = (
        st.session_state
        .committee_pending_answer
    )
    processing_error = (
        st.session_state
        .committee_processing_error
    )

    if processing:
        _render_processing_state(
            pending_answer
        )

        try:
            process_committee_answer(
                backend=backend,
                learner_answer=pending_answer,
            )

        except Exception as error:  # noqa: BLE001
            st.session_state[
                "committee_processing"
            ] = False
            st.session_state[
                "committee_processing_error"
            ] = (
                f"{type(error).__name__}: "
                f"{error}"
            )
            st.rerun()

        st.session_state[
            "committee_processing"
        ] = False
        st.session_state[
            "committee_processing_error"
        ] = ""
        st.session_state[
            "committee_pending_answer"
        ] = ""
        st.session_state[
            "committee_response_input"
        ] = ""

        st.rerun()

    if processing_error:
        _render_processing_error(
            error_text=processing_error,
            pending_answer=pending_answer,
        )
        _render_committee_record()
        return

    render_current_question(
        current_prompt
    )

    st.html(
        """
        <section class="ns-response-section-head">
            <div class="ns-eyebrow">
                ANALYST RESPONSE
            </div>

            <h2>
                Your response
            </h2>

            <p>
                Answer the committee question using relevant
                evidence, reasoning and the investment implication.
            </p>
        </section>
        """
    )

    learner_answer = st.text_area(
        "Response",
        label_visibility="collapsed",
        height=210,
        placeholder=(
            "Write your committee response here. "
            "Reference the filing evidence and explain "
            "how it supports, limits or changes the "
            "investment recommendation."
        ),
        key="committee_response_input",
    )

    can_submit = (
        len(
            learner_answer.strip()
        )
        >= 10
    )

    if not can_submit:
        st.caption(
            "Enter a response to enable assessment."
        )

    submitted = st.button(
        "Submit for assessment",
        type="primary",
        disabled=not can_submit,
        key="submit_committee_response",
    )

    if submitted:
        st.session_state[
            "committee_pending_answer"
        ] = learner_answer.strip()
        st.session_state[
            "committee_processing_error"
        ] = ""
        st.session_state[
            "committee_processing"
        ] = True
        st.rerun()

    _render_source_section(
        current_prompt.evidence,
        empty_message=(
            "This opening thesis question is policy-driven "
            "and does not require a separate challenge "
            "evidence bundle."
        ),
    )

    if st.session_state.turn_outcomes:
        render_latest_assessment()

    _render_committee_record()
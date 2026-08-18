from __future__ import annotations

from pathlib import Path

import streamlit as st


APP_STAGES = [
    "briefing",
    "initial",
    "committee",
    "final",
    "debrief",
]

STAGE_LABELS = {
    "briefing": "Case Brief",
    "initial": "Initial View",
    "committee": "Committee",
    "final": "Revised View",
    "debrief": "Debrief",
}


def _stage_index(
    stage: str,
) -> int:
    try:
        return APP_STAGES.index(stage)
    except ValueError:
        return 0


def _go_to_stage(
    stage: str,
) -> None:
    current = st.session_state.get(
        "ui_stage",
        "briefing",
    )

    furthest = st.session_state.get(
        "ui_furthest_stage_index",
        _stage_index(current),
    )

    if _stage_index(stage) <= furthest:
        st.session_state.ui_stage = stage
        st.rerun()


def _go_back() -> None:
    current = st.session_state.get(
        "ui_stage",
        "briefing",
    )
    current_index = _stage_index(current)

    if current_index <= 0:
        return

    st.session_state.ui_stage = APP_STAGES[
        current_index - 1
    ]
    st.rerun()


def apply_product_style() -> None:
    css_path = Path(__file__).with_name(
        "styles.css"
    )
    css = css_path.read_text(
        encoding="utf-8"
    )

    st.html(
        f"<style>{css}</style>"
    )


def render_topbar() -> None:
    """
    Brand chrome lives in the sidebar.

    This function remains so streamlit_app.py can keep the
    same call structure.
    """

    return


def render_stage_nav() -> None:
    current = st.session_state.get(
        "ui_stage",
        "briefing",
    )
    current_index = _stage_index(
        current
    )

    furthest = max(
        st.session_state.get(
            "ui_furthest_stage_index",
            0,
        ),
        current_index,
    )

    st.session_state[
        "ui_furthest_stage_index"
    ] = furthest

    st.html(
        f"""
        <style>
            [data-testid="stSidebar"]
            .st-key-sidebar_stage_{current}
            button {{
                opacity: 1 !important;
                background: #c8b8a7 !important;
                color: #201d1a !important;
                font-weight: 650 !important;
            }}
        </style>
        """
    )

    with st.sidebar:
        st.html(
            """
            <div class="ns-sidebar-brand">
                <div class="ns-sidebar-product">
                    NORTHSTAR
                </div>
                <div class="ns-sidebar-caption">
                    Investment Committee Training
                </div>
            </div>

            <div class="ns-active-case-heading">
                ACTIVE CASE
            </div>
            """
        )

        st.selectbox(
            "Active case",
            options=[
                "Microsoft · FY2025",
                "Apple · FY2025",
                "Amazon · FY2025",
                "Nvidia · FY2025",
                "Google · FY2025",
                "Meta · FY2025",
            ],
            index=0,
            key="northstar_case_selector",
            label_visibility="collapsed",
        )

        st.html(
            """
            <div class="ns-sidebar-case-helper">
                10-K research simulation
            </div>

            <div class="ns-sidebar-section-label">
                WORKFLOW
            </div>
            """
        )

        for index, stage in enumerate(
            APP_STAGES
        ):
            is_current = stage == current
            is_available = index <= furthest

            with st.container(
                key=f"sidebar_stage_{stage}"
            ):
                if is_current:
                    st.button(
                        STAGE_LABELS[stage],
                        key=f"stage_button_{stage}",
                        disabled=True,
                        use_container_width=True,
                    )
                elif is_available:
                    if st.button(
                        STAGE_LABELS[stage],
                        key=f"stage_button_{stage}",
                        use_container_width=True,
                    ):
                        _go_to_stage(stage)
                else:
                    st.button(
                        STAGE_LABELS[stage],
                        key=f"stage_button_{stage}",
                        disabled=True,
                        use_container_width=True,
                    )

        st.html(
            """
            <div class="ns-sidebar-footer">
                <div class="ns-sidebar-footer-label">
                    RESEARCH ENVIRONMENT
                </div>
                <div class="ns-sidebar-footer-value">
                    SEC filing + XBRL facts
                </div>
            </div>
            """
        )


def render_stage_footer() -> None:
    current = st.session_state.get(
        "ui_stage",
        "briefing",
    )
    current_index = _stage_index(current)

    if current_index <= 0:
        return

    previous = APP_STAGES[
        current_index - 1
    ]

    st.html(
        '<div class="ns-stage-footer-line"></div>'
    )

    with st.container(
        key="stage_footer"
    ):
        if st.button(
            f"← Previous · {STAGE_LABELS[previous]}",
            key="northstar_back",
            type="tertiary",
        ):
            _go_back()


def render_page_intro(
    *,
    eyebrow: str,
    title: str,
    copy: str | None = None,
    compact: bool = True,
) -> None:
    compact_class = (
        " compact"
        if compact
        else ""
    )

    copy_html = (
        f"""
        <p class="ns-page-copy">
            {copy}
        </p>
        """
        if copy
        else ""
    )

    st.html(
        f"""
        <section class="ns-page-intro{compact_class}">
            <div class="ns-eyebrow">
                {eyebrow}
            </div>

            <h1 class="ns-page-title">
                {title}
            </h1>

            {copy_html}
        </section>
        """
    )
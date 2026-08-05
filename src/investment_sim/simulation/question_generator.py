from __future__ import annotations

from investment_sim.schemas import (
    CaseSpec,
    NextAction,
    SimulationState,
)


def _issue_title(case: CaseSpec, issue_id: str | None) -> str:
    """Resolve an issue identifier to a readable title."""

    if issue_id is None:
        return "the investment thesis"

    for issue in case.material_issues:
        if issue.issue_id == issue_id:
            return issue.title

    raise ValueError(f"Unknown issue_id: {issue_id}")


def generate_template_question(
    action: NextAction,
    issue_id: str | None,
    case: CaseSpec,
    state: SimulationState,
) -> str:
    """
    Generate a deterministic development question.

    This will later be complemented by an evidence-grounded LLM generator.
    """

    issue_title = _issue_title(case, issue_id)

    templates = {
        NextAction.ASK_OPENING_THESIS: (
            "Summarise your investment recommendation and identify the "
            "strongest evidence supporting your thesis."
        ),
        NextAction.REQUEST_EVIDENCE: (
            "Which specific evidence from the case pack supports that claim?"
        ),
        NextAction.CHALLENGE_CONTRADICTION: (
            "Your answer appears inconsistent with the available evidence. "
            "Reconcile your claim with the reported figures."
        ),
        NextAction.CORRECT_NUMERICAL_ERROR: (
            "Please recalculate the relevant figure and explain how the "
            "corrected result affects your recommendation."
        ),
        NextAction.EXPLORE_UNCOVERED_ISSUE: (
            f"Your analysis has not yet addressed {issue_title}. "
            "How does this issue affect your recommendation?"
        ),
        NextAction.REQUEST_IMPLICATION: (
            "You have identified relevant evidence. What does it imply for "
            "the investment thesis and downside risk?"
        ),
        NextAction.INTRODUCE_COUNTERARGUMENT: (
            "Present the strongest evidence-based argument against your "
            "current recommendation."
        ),
        NextAction.RUN_STRESS_TEST: (
            "Assume the company underperforms its growth expectations while "
            "investment expenditure remains elevated. Would your "
            "recommendation change, and why?"
        ),
        NextAction.REQUEST_FINAL_RECOMMENDATION: (
            "State your final recommendation, its strongest supporting "
            "evidence, the principal downside risk, and your confidence."
        ),
    }

    if state.initial_recommendation is None:
        return templates[action]

    if action == NextAction.ASK_OPENING_THESIS:
        return (
            f"You initially selected "
            f"'{state.initial_recommendation.decision.value}'. "
            f"{templates[action]}"
        )

    return templates[action]
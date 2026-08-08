from __future__ import annotations

from collections.abc import Sequence

from investment_sim.financials.numerical_models import (
    NumericalVerificationResult,
)
from investment_sim.schemas import (
    AnswerAssessment,
)


def _format_numerical_error(
    result: NumericalVerificationResult,
) -> str:
    """Create a deterministic state-engine error message."""

    expected = (
        f"{result.expected_value:g} "
        f"{result.expected_unit}"
        if (
            result.expected_value is not None
            and result.expected_unit is not None
        )
        else "unknown"
    )

    return (
        f"{result.claim_text} "
        f"Stated={result.stated_value:g} "
        f"{result.stated_unit}; "
        f"expected={expected}."
    )


def add_deterministic_numerical_results(
    *,
    assessment: AnswerAssessment,
    results: Sequence[
        NumericalVerificationResult
    ],
) -> AnswerAssessment:
    """Add verified numerical errors to the engine assessment."""

    deterministic_errors = [
        _format_numerical_error(result)
        for result in results
        if result.status == "incorrect"
    ]

    combined_errors = list(
        dict.fromkeys(
            assessment.numerical_errors
            + deterministic_errors
        )
    )

    return assessment.model_copy(
        update={
            "numerical_errors": (
                combined_errors
            )
        }
    )
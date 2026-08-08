from investment_sim.financials.numerical_adapter import (
    add_deterministic_numerical_results,
)
from investment_sim.financials.numerical_models import (
    NumericalVerificationResult,
)
from investment_sim.schemas import (
    AnswerAssessment,
)


def build_assessment(
    *,
    numerical_errors: list[str] | None = None,
) -> AnswerAssessment:
    """
    Build the minimum engine assessment needed by the
    numerical adapter tests.

    model_construct is intentional because these tests
    target only numerical-error merging, rather than
    AnswerAssessment validation.
    """

    return AnswerAssessment.model_construct(
        numerical_errors=(
            list(numerical_errors)
            if numerical_errors is not None
            else []
        )
    )


def build_incorrect_result(
) -> NumericalVerificationResult:
    return NumericalVerificationResult(
        claim_text=(
            "Free cash flow was $60 billion."
        ),
        metric="free_cash_flow",
        stated_value=60.0,
        stated_unit="usd_billions",
        expected_value=71.6,
        expected_unit="usd_billions",
        status="incorrect",
        absolute_error=11.6,
        explanation=(
            "The learner's stated value differs "
            "materially from the value calculated "
            "from the frozen structured facts."
        ),
        source_fact_ids=[
            "operating_cash_flow",
            "capital_expenditure",
        ],
    )


def test_adds_deterministic_numerical_error(
) -> None:
    assessment = build_assessment()

    result = (
        add_deterministic_numerical_results(
            assessment=assessment,
            results=[
                build_incorrect_result()
            ],
        )
    )

    assert len(
        result.numerical_errors
    ) == 1

    assert (
        "Free cash flow was $60 billion."
        in result.numerical_errors[0]
    )

    assert (
        "expected=71.6 usd_billions"
        in result.numerical_errors[0]
    )

    # Pydantic model_copy should not mutate the
    # original assessment.
    assert (
        assessment.numerical_errors
        == []
    )


def test_correct_result_is_not_added_as_error(
) -> None:
    assessment = build_assessment(
        numerical_errors=[
            "Existing numerical error."
        ]
    )

    correct_result = (
        NumericalVerificationResult(
            claim_text=(
                "Revenue was about "
                "$281.7 billion."
            ),
            metric="revenue",
            stated_value=281.7,
            stated_unit="usd_billions",
            expected_value=281.724,
            expected_unit="usd_billions",
            status="correct",
            absolute_error=0.024,
            explanation=(
                "The learner's stated value is "
                "within the configured rounding "
                "tolerance."
            ),
            source_fact_ids=[
                "revenue"
            ],
        )
    )

    result = (
        add_deterministic_numerical_results(
            assessment=assessment,
            results=[
                correct_result
            ],
        )
    )

    assert result.numerical_errors == [
        "Existing numerical error."
    ]


def test_duplicate_numerical_errors_are_deduplicated(
) -> None:
    incorrect_result = (
        build_incorrect_result()
    )

    first = (
        add_deterministic_numerical_results(
            assessment=(
                build_assessment()
            ),
            results=[
                incorrect_result
            ],
        )
    )

    second = (
        add_deterministic_numerical_results(
            assessment=first,
            results=[
                incorrect_result
            ],
        )
    )

    assert len(
        second.numerical_errors
    ) == 1
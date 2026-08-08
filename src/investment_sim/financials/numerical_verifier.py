from __future__ import annotations

from investment_sim.financials.numerical_models import (
    ExtractedNumericalClaim,
    NumericalVerificationResult,
)
from investment_sim.financials.xbrl_facts import (
    FinancialFact,
    FinancialFactSet,
)


class NumericalVerificationError(RuntimeError):
    """Raised when structured financial facts are invalid."""


FACT_LABELS = {
    "revenue": "Revenue",
    "gross_profit": "Gross profit",
    "operating_income": "Operating income",
    "operating_cash_flow": (
        "Net cash provided by operating activities"
    ),
    "capital_expenditure": "Capital expenditure",
    "free_cash_flow": "Free cash flow",
}


def _fact_by_label(
    fact_set: FinancialFactSet,
    label: str,
) -> FinancialFact:
    matches = [
        fact
        for fact in fact_set.facts
        if fact.label == label
    ]

    if len(matches) != 1:
        raise NumericalVerificationError(
            f"Expected exactly one fact labelled "
            f"{label!r}, found {len(matches)}."
        )

    return matches[0]


def _convert_usd(
    value: int,
    unit: str,
) -> float:
    """Convert raw USD into the learner's stated unit."""

    if unit == "usd":
        return float(value)

    if unit == "usd_millions":
        return value / 1_000_000

    if unit == "usd_billions":
        return value / 1_000_000_000

    raise NumericalVerificationError(
        f"Unsupported monetary unit: {unit}"
    )


def _direct_metric(
    *,
    fact_set: FinancialFactSet,
    metric: str,
    requested_unit: str,
) -> tuple[float, list[str]]:
    label = FACT_LABELS[
        metric
    ]

    fact = _fact_by_label(
        fact_set,
        label,
    )

    value = _convert_usd(
        fact.value,
        requested_unit,
    )

    return value, [
        fact.fact_id
    ]


def _operating_margin(
    fact_set: FinancialFactSet,
) -> tuple[float, list[str]]:
    revenue = _fact_by_label(
        fact_set,
        "Revenue",
    )

    operating_income = _fact_by_label(
        fact_set,
        "Operating income",
    )

    if revenue.value == 0:
        raise NumericalVerificationError(
            "Cannot calculate operating margin "
            "when revenue is zero."
        )

    value = (
        operating_income.value
        / revenue.value
        * 100
    )

    return value, [
        operating_income.fact_id,
        revenue.fact_id,
    ]


def _gross_margin(
    fact_set: FinancialFactSet,
) -> tuple[float, list[str]]:
    revenue = _fact_by_label(
        fact_set,
        "Revenue",
    )

    gross_profit = _fact_by_label(
        fact_set,
        "Gross profit",
    )

    if revenue.value == 0:
        raise NumericalVerificationError(
            "Cannot calculate gross margin "
            "when revenue is zero."
        )

    value = (
        gross_profit.value
        / revenue.value
        * 100
    )

    return value, [
        gross_profit.fact_id,
        revenue.fact_id,
    ]


def _is_close(
    *,
    stated: float,
    expected: float,
    unit: str,
) -> bool:
    """
    Apply reproducible tolerances.

    Percentages allow 0.2 percentage points.
    Monetary values allow 0.5% relative error to accommodate
    reasonable learner rounding.
    """

    error = abs(
        stated - expected
    )

    if unit == "percent":
        return error <= 0.2

    tolerance = max(
        abs(expected) * 0.005,
        0.01,
    )

    return error <= tolerance


def verify_numerical_claim(
    *,
    claim: ExtractedNumericalClaim,
    fact_set: FinancialFactSet,
) -> NumericalVerificationResult:
    """Verify one extracted claim using deterministic facts."""

    if claim.metric is None:
        return NumericalVerificationResult(
            claim_text=claim.claim_text,
            metric=None,
            stated_value=claim.stated_value,
            stated_unit=claim.unit,
            status="unverifiable",
            explanation=(
                "The numerical claim does not map to a "
                "supported structured financial metric."
            ),
        )

    if (
        claim.period_end is not None
        and claim.period_end
        != fact_set.period_end
    ):
        return NumericalVerificationResult(
            claim_text=claim.claim_text,
            metric=claim.metric,
            stated_value=claim.stated_value,
            stated_unit=claim.unit,
            status="unverifiable",
            explanation=(
                "The claim refers to a period that does "
                "not match the frozen FY2025 fact set."
            ),
        )

    if claim.metric in FACT_LABELS:
        if claim.unit == "percent":
            return NumericalVerificationResult(
                claim_text=claim.claim_text,
                metric=claim.metric,
                stated_value=claim.stated_value,
                stated_unit=claim.unit,
                status="unverifiable",
                explanation=(
                    "A direct monetary metric was expressed "
                    "as a percentage and cannot be compared "
                    "deterministically."
                ),
            )

        expected_value, source_fact_ids = (
            _direct_metric(
                fact_set=fact_set,
                metric=claim.metric,
                requested_unit=claim.unit,
            )
        )

    elif claim.metric == "operating_margin":
        if claim.unit != "percent":
            return NumericalVerificationResult(
                claim_text=claim.claim_text,
                metric=claim.metric,
                stated_value=claim.stated_value,
                stated_unit=claim.unit,
                status="unverifiable",
                explanation=(
                    "Operating margin must be stated "
                    "as a percentage."
                ),
            )

        expected_value, source_fact_ids = (
            _operating_margin(
                fact_set
            )
        )

    elif claim.metric == "gross_margin":
        if claim.unit != "percent":
            return NumericalVerificationResult(
                claim_text=claim.claim_text,
                metric=claim.metric,
                stated_value=claim.stated_value,
                stated_unit=claim.unit,
                status="unverifiable",
                explanation=(
                    "Gross margin must be stated "
                    "as a percentage."
                ),
            )

        expected_value, source_fact_ids = (
            _gross_margin(
                fact_set
            )
        )

    else:
        return NumericalVerificationResult(
            claim_text=claim.claim_text,
            metric=claim.metric,
            stated_value=claim.stated_value,
            stated_unit=claim.unit,
            status="unverifiable",
            explanation=(
                "The metric is not implemented by the "
                "deterministic verifier."
            ),
        )

    correct = _is_close(
        stated=claim.stated_value,
        expected=expected_value,
        unit=claim.unit,
    )

    error = abs(
        claim.stated_value
        - expected_value
    )

    return NumericalVerificationResult(
        claim_text=claim.claim_text,
        metric=claim.metric,
        stated_value=claim.stated_value,
        stated_unit=claim.unit,
        expected_value=expected_value,
        expected_unit=claim.unit,
        status=(
            "correct"
            if correct
            else "incorrect"
        ),
        absolute_error=error,
        explanation=(
            "The learner's stated value is within "
            "the configured rounding tolerance."
            if correct
            else (
                "The learner's stated value differs "
                "materially from the value calculated "
                "from the frozen structured facts."
            )
        ),
        source_fact_ids=source_fact_ids,
    )


def verify_numerical_claims(
    *,
    claims: list[
        ExtractedNumericalClaim
    ],
    fact_set: FinancialFactSet,
) -> list[
    NumericalVerificationResult
]:
    """Verify all extracted claims."""

    return [
        verify_numerical_claim(
            claim=claim,
            fact_set=fact_set,
        )
        for claim in claims
    ]
from investment_sim.financials.numerical_models import (
    ExtractedNumericalClaim,
)
from investment_sim.financials.numerical_verifier import (
    verify_numerical_claim,
)
from investment_sim.financials.xbrl_facts import (
    FinancialFact,
    FinancialFactSet,
)

ACCESSION = (
    "0000950170-25-100235"
)


def build_fact(
    *,
    fact_id: str,
    label: str,
    value: int,
) -> FinancialFact:
    return FinancialFact(
        fact_id=fact_id,
        concept=fact_id,
        label=label,
        value=value,
        unit="USD",
        fiscal_year=2025,
        fiscal_period="FY",
        period_start="2024-07-01",
        period_end="2025-06-30",
        filing_date="2025-07-30",
        accession=ACCESSION,
        form="10-K",
        source_url="https://example.test",
    )


def build_fact_set() -> FinancialFactSet:
    return FinancialFactSet(
        case_id="test_case",
        company_name="Test Company",
        cik="0000000000",
        accession=ACCESSION,
        filing_date="2025-07-30",
        period_end="2025-06-30",
        source_url="https://example.test",
        facts=[
            build_fact(
                fact_id="revenue",
                label="Revenue",
                value=281_724_000_000,
            ),
            build_fact(
                fact_id="gross_profit",
                label="Gross profit",
                value=193_893_000_000,
            ),
            build_fact(
                fact_id="operating_income",
                label="Operating income",
                value=128_528_000_000,
            ),
            build_fact(
                fact_id="operating_cash_flow",
                label=(
                    "Net cash provided by "
                    "operating activities"
                ),
                value=136_200_000_000,
            ),
            build_fact(
                fact_id="capital_expenditure",
                label="Capital expenditure",
                value=64_600_000_000,
            ),
            build_fact(
                fact_id="free_cash_flow",
                label="Free cash flow",
                value=71_600_000_000,
            ),
        ],
    )


def test_correct_revenue_claim() -> None:
    claim = ExtractedNumericalClaim(
        claim_text=(
            "Revenue was about $281.7 billion."
        ),
        metric="revenue",
        stated_value=281.7,
        unit="usd_billions",
        period_end="2025-06-30",
    )

    result = verify_numerical_claim(
        claim=claim,
        fact_set=build_fact_set(),
    )

    assert result.status == "correct"


def test_wrong_free_cash_flow_claim() -> None:
    claim = ExtractedNumericalClaim(
        claim_text=(
            "Free cash flow was $60 billion."
        ),
        metric="free_cash_flow",
        stated_value=60.0,
        unit="usd_billions",
        period_end="2025-06-30",
    )

    result = verify_numerical_claim(
        claim=claim,
        fact_set=build_fact_set(),
    )

    assert result.status == "incorrect"

    assert (
        result.expected_value
        == 71.6
    )


def test_operating_margin_is_calculated() -> None:
    claim = ExtractedNumericalClaim(
        claim_text=(
            "Operating margin was about 45.6%."
        ),
        metric="operating_margin",
        stated_value=45.6,
        unit="percent",
        period_end="2025-06-30",
    )

    result = verify_numerical_claim(
        claim=claim,
        fact_set=build_fact_set(),
    )

    assert result.status == "correct"

    assert result.expected_value is not None

    assert abs(
        result.expected_value
        - 45.62
    ) < 0.1


def test_unsupported_segment_metric_is_unverifiable() -> None:
    claim = ExtractedNumericalClaim(
        claim_text=(
            "Azure grew 34%."
        ),
        metric=None,
        stated_value=34.0,
        unit="percent",
    )

    result = verify_numerical_claim(
        claim=claim,
        fact_set=build_fact_set(),
    )

    assert result.status == "unverifiable"
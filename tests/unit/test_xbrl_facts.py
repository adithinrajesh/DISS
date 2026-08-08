from investment_sim.financials.xbrl_facts import (
    FinancialFact,
    derive_free_cash_flow,
)


def build_fact(
    *,
    fact_id: str,
    concept: str,
    label: str,
    value: int,
) -> FinancialFact:
    return FinancialFact(
        fact_id=fact_id,
        concept=concept,
        label=label,
        value=value,
        unit="USD",
        fiscal_year=2025,
        fiscal_period="FY",
        period_start="2024-07-01",
        period_end="2025-06-30",
        filing_date="2025-07-30",
        accession=(
            "0000950170-25-100235"
        ),
        form="10-K",
        source_url=(
            "https://data.sec.gov/"
            "test"
        ),
    )


def test_free_cash_flow_is_deterministic() -> None:
    operating_cash_flow = build_fact(
        fact_id="operating_cash_flow",
        concept=(
            "NetCashProvidedByUsedIn"
            "OperatingActivities"
        ),
        label="Operating cash flow",
        value=136_000_000_000,
    )

    capital_expenditure = build_fact(
        fact_id="capital_expenditure",
        concept=(
            "PaymentsToAcquireProperty"
            "PlantAndEquipment"
        ),
        label="Capital expenditure",
        value=70_000_000_000,
    )

    result = derive_free_cash_flow(
        operating_cash_flow=(
            operating_cash_flow
        ),
        capital_expenditure=(
            capital_expenditure
        ),
    )

    assert result.value == (
        66_000_000_000
    )

    assert result.derived is True

    assert result.source_fact_ids == [
        "operating_cash_flow",
        "capital_expenditure",
    ]


def test_financial_fact_preserves_accession() -> None:
    fact = build_fact(
        fact_id="revenue",
        concept="Revenue",
        label="Revenue",
        value=281_724_000_000,
    )

    assert fact.accession == (
        "0000950170-25-100235"
    )

    assert (
        fact.period_end
        == "2025-06-30"
    )
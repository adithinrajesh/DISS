from __future__ import annotations

from investment_sim.financials.xbrl_facts import (
    FinancialFact,
    FinancialFactSet,
)
from investment_sim.ml.northstar_features import (
    NorthstarFinancialInputs,
)


def _fact_by_label(
    fact_set: FinancialFactSet,
    label: str,
) -> FinancialFact:
    for fact in fact_set.facts:
        if fact.label == label:
            return fact

    raise ValueError(
        f"Required structured financial fact not found: {label}"
    )


def build_northstar_inputs_from_fact_set(
    fact_set: FinancialFactSet,
) -> NorthstarFinancialInputs:
    revenue = _fact_by_label(
        fact_set,
        "Revenue",
    )

    previous_revenue = _fact_by_label(
        fact_set,
        "Revenue FY2024",
    )

    operating_income = _fact_by_label(
        fact_set,
        "Operating income",
    )

    net_income = _fact_by_label(
        fact_set,
        "Net income",
    )

    current_assets = _fact_by_label(
        fact_set,
        "Current assets",
    )

    current_liabilities = _fact_by_label(
        fact_set,
        "Current liabilities",
    )

    total_assets = _fact_by_label(
        fact_set,
        "Total assets",
    )

    total_liabilities = _fact_by_label(
        fact_set,
        "Total liabilities",
    )

    return NorthstarFinancialInputs(
        revenue=float(revenue.value),
        previous_revenue=float(previous_revenue.value),
        operating_income=float(operating_income.value),
        net_income=float(net_income.value),
        current_assets=float(current_assets.value),
        current_liabilities=float(current_liabilities.value),
        total_assets=float(total_assets.value),
        total_liabilities=float(total_liabilities.value),
    )
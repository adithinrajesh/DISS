from __future__ import annotations

from investment_sim.ml.models import FinancialRiskFeatures


def _safe_divide(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def build_financial_risk_features(
    *,
    revenue: float,
    previous_revenue: float,
    operating_income: float,
    net_income: float,
    operating_cash_flow: float,
    capital_expenditure: float,
    total_debt: float,
    total_assets: float,
    current_assets: float,
    current_liabilities: float,
    interest_expense: float,
) -> FinancialRiskFeatures:
    revenue_growth = _safe_divide(
        revenue - previous_revenue,
        previous_revenue,
    )

    operating_margin = _safe_divide(
        operating_income,
        revenue,
    )

    net_margin = _safe_divide(
        net_income,
        revenue,
    )

    operating_cash_flow_margin = _safe_divide(
        operating_cash_flow,
        revenue,
    )

    free_cash_flow = operating_cash_flow - capital_expenditure

    free_cash_flow_margin = _safe_divide(
        free_cash_flow,
        revenue,
    )

    capex_intensity = _safe_divide(
        capital_expenditure,
        revenue,
    )

    leverage_ratio = _safe_divide(
        total_debt,
        total_assets,
    )

    current_ratio = _safe_divide(
        current_assets,
        current_liabilities,
    )

    interest_coverage = _safe_divide(
        operating_income,
        interest_expense,
    )

    return FinancialRiskFeatures(
        leverage_ratio=leverage_ratio,
        operating_margin=operating_margin,
        net_margin=net_margin,
        revenue_growth=revenue_growth,
        operating_cash_flow_margin=operating_cash_flow_margin,
        free_cash_flow_margin=free_cash_flow_margin,
        capex_intensity=capex_intensity,
        current_ratio=current_ratio,
        interest_coverage=interest_coverage,
    )
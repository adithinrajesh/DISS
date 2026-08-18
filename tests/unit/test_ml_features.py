import pytest

from investment_sim.ml.features import build_financial_risk_features


def test_build_financial_risk_features() -> None:
    features = build_financial_risk_features(
        revenue=200.0,
        previous_revenue=180.0,
        operating_income=40.0,
        net_income=30.0,
        operating_cash_flow=50.0,
        capital_expenditure=20.0,
        total_debt=60.0,
        total_assets=300.0,
        current_assets=100.0,
        current_liabilities=50.0,
        interest_expense=5.0,
    )

    assert features.revenue_growth == pytest.approx(0.111111, rel=1e-5)
    assert features.operating_margin == pytest.approx(0.20)
    assert features.net_margin == pytest.approx(0.15)
    assert features.operating_cash_flow_margin == pytest.approx(0.25)
    assert features.free_cash_flow_margin == pytest.approx(0.15)
    assert features.capex_intensity == pytest.approx(0.10)
    assert features.leverage_ratio == pytest.approx(0.20)
    assert features.current_ratio == pytest.approx(2.0)
    assert features.interest_coverage == pytest.approx(8.0)


def test_zero_denominators_are_safe() -> None:
    features = build_financial_risk_features(
        revenue=0.0,
        previous_revenue=0.0,
        operating_income=0.0,
        net_income=0.0,
        operating_cash_flow=0.0,
        capital_expenditure=0.0,
        total_debt=0.0,
        total_assets=0.0,
        current_assets=0.0,
        current_liabilities=0.0,
        interest_expense=0.0,
    )

    assert features.revenue_growth == 0.0
    assert features.operating_margin == 0.0
    assert features.current_ratio == 0.0
    assert features.interest_coverage == 0.0
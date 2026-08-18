import pytest

from investment_sim.ml.dataset import FEATURE_COLUMNS
from investment_sim.ml.northstar_features import (
    NorthstarFinancialInputs,
    build_northstar_ml_features,
)


def test_build_northstar_ml_features() -> None:
    inputs = NorthstarFinancialInputs(
        revenue=200.0,
        previous_revenue=180.0,
        operating_income=40.0,
        net_income=30.0,
        current_assets=100.0,
        current_liabilities=50.0,
        total_assets=300.0,
        total_liabilities=120.0,
    )

    features = build_northstar_ml_features(
        inputs
    )

    assert list(features.columns) == FEATURE_COLUMNS
    assert len(features) == 1

    row = features.iloc[0]

    assert row[
        "Current_assets/short_term_liabilities"
    ] == pytest.approx(2.0)

    assert row[
        "Working_capital/total_assets"
    ] == pytest.approx(50.0 / 300.0)

    assert row[
        "Net_profit/total_assets"
    ] == pytest.approx(30.0 / 300.0)

    assert row[
        "EBIT/total_assets"
    ] == pytest.approx(40.0 / 300.0)

    assert row[
        "Net_profit/total_operating_revenue"
    ] == pytest.approx(30.0 / 200.0)

    assert row[
        "EBIT/total_operating_revenue"
    ] == pytest.approx(40.0 / 200.0)

    assert row[
        "Total_liabilities/total_assets"
    ] == pytest.approx(120.0 / 300.0)

    assert row[
        "Operating_revenue_growth"
    ] == pytest.approx(
        (200.0 - 180.0) / 180.0
    )
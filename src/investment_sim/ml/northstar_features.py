from __future__ import annotations

import pandas as pd
from pydantic import BaseModel, Field

from investment_sim.ml.dataset import FEATURE_COLUMNS


class NorthstarFinancialInputs(BaseModel):
    revenue: float = Field(gt=0.0)
    previous_revenue: float = Field(gt=0.0)

    operating_income: float
    net_income: float

    current_assets: float = Field(ge=0.0)
    current_liabilities: float = Field(gt=0.0)

    total_assets: float = Field(gt=0.0)
    total_liabilities: float = Field(ge=0.0)


def build_northstar_ml_features(
    inputs: NorthstarFinancialInputs,
) -> pd.DataFrame:
    working_capital = (
        inputs.current_assets
        - inputs.current_liabilities
    )

    operating_revenue_growth = (
        inputs.revenue - inputs.previous_revenue
    ) / inputs.previous_revenue

    values = {
        "Current_assets/short_term_liabilities": (
            inputs.current_assets
            / inputs.current_liabilities
        ),
        "Working_capital/total_assets": (
            working_capital
            / inputs.total_assets
        ),
        "Net_profit/total_assets": (
            inputs.net_income
            / inputs.total_assets
        ),
        "EBIT/total_assets": (
            inputs.operating_income
            / inputs.total_assets
        ),
        "Net_profit/total_operating_revenue": (
            inputs.net_income
            / inputs.revenue
        ),
        "EBIT/total_operating_revenue": (
            inputs.operating_income
            / inputs.revenue
        ),
        "Total_liabilities/total_assets": (
            inputs.total_liabilities
            / inputs.total_assets
        ),
        "Operating_revenue_growth": (
            operating_revenue_growth
        ),
    }

    return pd.DataFrame(
        [[values[column] for column in FEATURE_COLUMNS]],
        columns=FEATURE_COLUMNS,
    )
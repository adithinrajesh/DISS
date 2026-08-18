from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class RiskBucket(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class FinancialRiskFeatures(BaseModel):
    leverage_ratio: float
    operating_margin: float
    net_margin: float
    revenue_growth: float
    operating_cash_flow_margin: float
    free_cash_flow_margin: float
    capex_intensity: float
    current_ratio: float
    interest_coverage: float


class FinancialRiskPrediction(BaseModel):
    distress_probability: float = Field(ge=0.0, le=1.0)
    risk_bucket: RiskBucket
    top_drivers: list[str] = Field(default_factory=list)
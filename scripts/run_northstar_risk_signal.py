from __future__ import annotations

import json
from pathlib import Path

from investment_sim.financials.xbrl_facts import FinancialFactSet
from investment_sim.ml.service import FinancialRiskService
from investment_sim.ml.xbrl_adapter import build_northstar_inputs_from_fact_set

FACT_SET_PATH = Path(
    "data/processed/financial_facts/northstar_fy2025.json"
)


def main() -> None:
    fact_set = FinancialFactSet.model_validate_json(
        FACT_SET_PATH.read_text(
            encoding="utf-8",
        )
    )

    inputs = build_northstar_inputs_from_fact_set(
        fact_set
    )

    service = FinancialRiskService()

    signal = service.predict(
        inputs
    )

    print("\nNorthstar financial risk signal")
    print(
        json.dumps(
            {
                "calibrated_probability": (
                    signal.calibrated_probability
                ),
                "benchmark_prevalence": (
                    signal.benchmark_prevalence
                ),
                "relative_risk": (
                    signal.relative_risk
                ),
                "risk_bucket": (
                    signal.risk_bucket.value
                ),
                "threshold": (
                    signal.threshold
                ),
                "top_drivers": [
                    {
                        "feature": driver.feature,
                        "feature_value": (
                            driver.feature_value
                        ),
                        "shap_value": (
                            driver.shap_value
                        ),
                        "direction": (
                            driver.direction
                        ),
                    }
                    for driver in signal.top_drivers
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
# Northstar auxiliary financial-risk worked example

| calibrated_distress_probability | benchmark_prevalence | relative_risk | risk_bucket | decision_threshold | top_drivers_json |
|---|---:|---:|---:|---:|---:|
| 0.000310 | 0.003061 | 0.101134 | low | 0.040000 | [{"rank": 1, "feature": "Total_liabilities/total_assets", "feature_value": 0.44510931287893596, "shap_value": -1.108668565750122, "direction": "decreases_risk"}, {"rank": 2, "feature": "Working_capital/total_assets", "feature_value": 0.08063450419464849, "shap_value": -0.1560678780078888, "direction": "decreases_risk"}, {"rank": 3, "feature": "Net_profit/total_assets", "feature_value": 0.16450970350709124, "shap_value": -0.12179062515497208, "direction": "decreases_risk"}, {"rank": 4, "feature": "Current_assets/short_term_liabilities", "feature_value": 1.3534464445042416, "shap_value": -0.11088107526302338, "direction": "decreases_risk"}, {"rank": 5, "feature": "EBIT/total_assets", "feature_value": 0.2076371196908577, "shap_value": -0.09617098420858383, "direction": "decreases_risk"}] |

Note: This is an auxiliary financial-distress signal. SHAP driver direction is predictive, not causal.

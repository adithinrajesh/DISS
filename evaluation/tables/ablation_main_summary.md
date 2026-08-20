# Northstar balanced A/B/C/D ablation

| condition | runs | completion_rate | mean_turns | forced_max_turn_guard_rate | supported_claim_rate | partial_claim_rate | unsupported_claim_rate | contradicted_claim_rate | not_verifiable_claim_rate | evidence_attribution_coverage | mean_focus_issue_coverage_rate | numerical_correction_trigger_rate | mean_llm_latency_seconds_per_run | mean_total_tokens_per_run | retry_call_rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 7 | 1.000000 | 7.000000 | 1.000000 | 0.081081 | 0.054054 | 0.000000 | 0.000000 | 0.864865 | 0.000000 | 0.380952 | nan | 75.216032 | 20150.428571 | 0.021505 |
| B | 7 | 1.000000 | 7.000000 | 1.000000 | 0.103093 | 0.175258 | 0.268041 | 0.072165 | 0.381443 | 0.587629 | 0.333333 | nan | 105.156318 | 28123.142857 | 0.052083 |
| C | 7 | 1.000000 | 5.714286 | 0.000000 | 0.181818 | 0.125000 | 0.363636 | 0.011364 | 0.318182 | 0.579545 | 0.428571 | nan | 90.762639 | 25092.571429 | 0.098765 |
| D | 7 | 1.000000 | 5.571429 | 0.000000 | 0.121951 | 0.170732 | 0.304878 | 0.012195 | 0.390244 | 0.573171 | 0.476190 | 1.000000 | 66.378087 | 25292.000000 | 0.089888 |

Note: Uses the earliest run for each of seven analyst profiles in each condition, preserving the balanced 28-run first-pass design. Robustness repeats are reported separately.

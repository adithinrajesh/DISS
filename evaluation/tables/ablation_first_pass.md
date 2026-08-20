# Northstar A/B/C/D Ablation Summary

| condition | runs | completion_rate | supported_claim_rate | unsupported_claim_rate | evidence_attribution_coverage | mean_question_addressed_rate | mean_focus_issue_coverage_rate | policy_accuracy | numerical_correction_trigger_rate | mean_llm_latency_seconds_per_run | mean_total_tokens_per_run | retry_call_rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 23.0 | 1.000 | 0.073 | 0.012 | 0.000 | 0.000 | 0.348 |  |  | 71.45 | 20318.7 | 0.023 |
| B | 23.0 | 1.000 | 0.106 | 0.271 | 0.563 | 0.025 | 0.333 |  |  | 97.67 | 28839.6 | 0.068 |
| C | 23.0 | 1.000 | 0.152 | 0.293 | 0.599 | 0.022 | 0.464 | 0.409 |  | 72.37 | 25169.6 | 0.091 |
| D | 23.0 | 1.000 | 0.135 | 0.260 | 0.615 | 0.025 | 0.493 | 0.407 | 1.000 | 1581.15 | 26262.4 | 0.092 |

Notes:

- Rates are descriptive system-behaviour metrics.
- Policy accuracy uses only turns with an explicit expected-action label.
- Evidence attribution coverage is the proportion of assessed claims carrying at least one evidence identifier.
- Numerical correction trigger rate is computed only on turns with at least one deterministic incorrect result.
- LLM numerical concerns and deterministic numerical verification remain separate.
- With one run per condition/profile, these results are a first-pass ablation, not a robustness estimate.

# Northstar failure taxonomy

| Failure type | Measurement | Count | Rate | Denominator unit | Likely source |
|---|---:|---:|---:|---:|---:|
| retrieval_miss | observed_proxy | 0.000 | 0.000 | retrieval-enabled turns | retrieval pipeline |
| irrelevant_retrieved_evidence | not_independently_measured | n/a | n/a |  | retrieval ranking |
| unsupported_generated_claim | not_independently_measured | n/a | n/a |  | question generation / grounding |
| evidence_attribution_failure | proxy | 112.000 | 0.419 | claims in retrieval-enabled conditions | evidence attribution / assessor |
| assessor_misclassification | not_independently_measured | n/a | n/a |  | LLM assessor |
| incorrect_state_transition | controlled_test | 0.000 | 0.000 | controlled transition cases | deterministic state engine |
| inappropriate_next_action | controlled_test | 0.000 | 0.000 | strict controlled action cases | deterministic next-action policy |
| repeated_redundant_question | exact_text_proxy | 2.000 | 0.011 | primary turns | question generation |
| weak_follow_up_question | not_independently_measured | n/a | n/a |  | question generation |
| numerical_extraction_failure | not_independently_measured | n/a | n/a |  | LLM numerical-claim extractor |
| numerical_verification_failure | controlled_test | 0.000 | 0.000 | controlled numerical cases | deterministic numerical verifier |
| unverifiable_numerical_claim | observed | 5.000 | 0.278 | deterministic numerical results | unsupported metric, period or unit |
| api_timeout_or_failure | observed | 0.000 | 0.000 | LLM provider call records | provider / network |
| malformed_structured_response | observed | 0.000 | 0.000 | LLM provider call records | LLM structured generation / parsing |
| calibration_ml_limitation | documented_limitation | n/a | n/a |  | auxiliary ML subsystem |
| out_of_distribution_ml_input | not_independently_measured | n/a | n/a |  | auxiliary ML subsystem |

Notes:

- Proxy and not-independently-measured rows must be interpreted cautiously.
- The summary uses the balanced primary 28-run ablation where applicable.

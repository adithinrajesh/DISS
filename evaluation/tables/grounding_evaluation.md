# Northstar grounding evaluation

| Condition | Claims | Supported | Partial | Unsupported | Contradicted | Not verifiable | Evidence attribution | Empty retrieval-turn proxy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 74 | 0.081 | 0.054 | 0.000 | 0.000 | 0.865 | 0.000 | n/a |
| B | 97 | 0.103 | 0.175 | 0.268 | 0.072 | 0.381 | 0.588 | 0.000 |
| C | 88 | 0.182 | 0.125 | 0.364 | 0.011 | 0.318 | 0.580 | 0.000 |
| D | 82 | 0.122 | 0.171 | 0.305 | 0.012 | 0.390 | 0.573 | 0.000 |

Notes:

- The main grounding table uses the earliest run for each condition/profile, preserving the balanced 28-run first-pass design rather than overweighting profiles used in robustness repeats.
- `retrieval_empty_turn_rate` is only an operational proxy for retrieval absence. It does not measure whether retrieved evidence was relevant.
- Claim support labels are produced by the structured assessor, so they are system-behaviour measures rather than independent human gold labels.
- Numerical verification is excluded from these grounding metrics and is evaluated separately.

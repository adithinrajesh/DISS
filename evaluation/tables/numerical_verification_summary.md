# Northstar controlled numerical verification evaluation

| Metric | Result |
|---|---:|
| Cases | 20 |
| Verifiable Cases | 16 |
| Expected Unverifiable Cases | 4 |
| Exact Three Class Accuracy | 1.000 |
| True Positives Incorrect | 6 |
| True Negatives Correct | 10 |
| False Positives Incorrect | 0 |
| False Negatives Incorrect | 0 |
| Unexpected Unverifiable On Verifiable Cases | 0 |
| Incorrect Claim Precision | 1.000 |
| Incorrect Claim Recall | 1.000 |
| Incorrect Claim F1 | 1.000 |
| Unverifiable Detection Rate | 1.000 |

Notes:

- `incorrect` is treated as the positive class for precision, recall and F1 because it is the condition that should trigger deterministic correction.
- Expected `unverifiable` cases are reported separately and are not forced into the binary correct/incorrect confusion matrix.
- This evaluates the deterministic verifier given structured extracted claims. LLM numerical-claim extraction is a separate possible failure source.

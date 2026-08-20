# Northstar efficiency summary

| Condition | Runs | Mean LLM latency/turn (s) | Mean LLM latency/session (s) | Mean tokens/turn | Mean tokens/session | Provider call failure rate |
|---|---:|---:|---:|---:|---:|---:|
| A | 7 | 10.745 | 75.216 | 2878.633 | 20150.429 | 0.000 |
| B | 7 | 15.022 | 105.156 | 4017.592 | 28123.143 | 0.000 |
| C | 7 | 15.883 | 90.763 | 4391.200 | 25092.571 | 0.000 |
| D | 7 | 11.914 | 66.378 | 4539.590 | 25292.000 | 0.000 |

Notes:

- Uses the balanced 28-run first-pass design.
- API cost is omitted because exact historical pricing was not reconstructed reliably.

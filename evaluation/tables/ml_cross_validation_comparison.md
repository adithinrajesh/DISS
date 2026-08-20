# Northstar auxiliary ML cross-validation comparison

| model | roc_auc_mean | roc_auc_std | pr_auc_mean | pr_auc_std | precision_mean | precision_std | recall_mean | recall_std | f1_mean | f1_std | brier_score_mean | brier_score_std |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| logistic_regression | 0.884375 | 0.009456 | 0.029810 | 0.001916 | 0.039076 | 0.002313 | 0.333672 | 0.081474 | 0.069705 | 0.005181 | 0.126123 | 0.002571 |
| xgboost | 0.910849 | 0.005506 | 0.043831 | 0.003635 | 0.059654 | 0.002724 | 0.319278 | 0.073648 | 0.100046 | 0.007047 | 0.103986 | 0.006379 |

Note: The supervised model predicts one-year financial distress in V4FinBench. It does not predict investment returns or determine the recommendation.

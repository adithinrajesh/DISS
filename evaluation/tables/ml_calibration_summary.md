# Northstar auxiliary ML calibration

| split | raw_roc_auc | calibrated_roc_auc | raw_pr_auc | calibrated_pr_auc | raw_brier_score | calibrated_brier_score | mean_raw_probability | mean_calibrated_probability | observed_prevalence | calibrated_threshold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| test | 0.910691 | 0.910691 | 0.041085 | 0.041085 | 0.106894 | 0.002981 | 0.252364 | 0.003125 | 0.003071 | 0.050000 |

Note: Calibration changes probability behaviour and Brier score while preserving ranking metrics such as ROC-AUC and PR-AUC.

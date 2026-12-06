# Experiment 5: nested tuning for XGBoost (+group), 10 outer folds

| setup | outer accuracy % | ROC-AUC |
|---|---:|---:|
| fixed | 83.3 | 0.888 |
| nested search | 83.9 | 0.888 |

Difference (nested - fixed): +0.61 pts, corrected t = 0.79, p = 0.451.
Mean best inner-CV accuracy across folds: 83.1%. The inner score is what you see if you report the search result directly; only the outer score is an honest estimate.

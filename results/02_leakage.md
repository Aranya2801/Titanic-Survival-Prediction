# Experiment 2: leakage

| model | setup | accuracy % | 95% CI | ROC-AUC | vs clean (pts) | p |
|---|---|---:|---|---:|---:|---:|
| logreg | clean | 80.9 | 78.7 to 83.1 | 0.853 | +0.00 |  |
| logreg | group (oof) | 82.5 | 80.2 to 84.9 | 0.879 | +1.64 | 0.0327 |
| logreg | group (loo, precomputed) | 82.5 | 79.9 to 85.0 | 0.878 | +1.57 | 0.0603 |
| logreg | group (incl. self) | 98.7 | 98.0 to 99.4 | 0.998 | +17.80 | 2.98e-21 |
| logreg | boat column | 97.6 | 96.7 to 98.5 | 0.994 | +16.67 | 2.49e-17 |
| xgboost | clean | 81.6 | 79.6 to 83.5 | 0.871 | +0.00 |  |
| xgboost | group (oof) | 82.6 | 80.5 to 84.7 | 0.888 | +1.01 | 0.255 |
| xgboost | group (loo, precomputed) | 82.8 | 80.9 to 84.7 | 0.888 | +1.24 | 0.114 |
| xgboost | group (incl. self) | 98.5 | 97.8 to 99.2 | 0.999 | +16.96 | 1.92e-21 |
| xgboost | boat column | 97.3 | 96.2 to 98.3 | 0.994 | +15.69 | 2.19e-18 |

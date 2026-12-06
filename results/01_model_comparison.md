# Experiment 1: model comparison (5 x 10-fold CV, n = 1309)

| model | accuracy % | 95% CI | ROC-AUC | Brier |
|---|---:|---|---:|---:|
| random_forest+group | 83.6 | 81.4 to 85.8 | 0.887 | 0.122 |
| soft_vote+group | 83.4 | 81.2 to 85.6 | 0.890 | 0.120 |
| svm_rbf+group | 83.0 | 80.9 to 85.1 | 0.869 | 0.138 |
| xgboost+group | 82.6 | 80.5 to 84.7 | 0.888 | 0.123 |
| hist_gb+group | 82.5 | 80.6 to 84.5 | 0.885 | 0.124 |
| logreg+group | 82.5 | 80.2 to 84.9 | 0.879 | 0.127 |
| soft_vote | 81.9 | 79.9 to 83.9 | 0.871 | 0.132 |
| hist_gb | 81.6 | 79.4 to 83.9 | 0.870 | 0.132 |
| xgboost | 81.6 | 79.6 to 83.5 | 0.871 | 0.132 |
| random_forest | 81.4 | 79.3 to 83.5 | 0.869 | 0.133 |
| logreg | 80.9 | 78.7 to 83.1 | 0.853 | 0.140 |
| svm_rbf | 80.5 | 78.5 to 82.5 | 0.847 | 0.154 |
| gender_rule | 78.0 | 75.8 to 80.2 | 0.761 | 0.170 |

Corrected resampled t-test (Nadeau & Bengio), accuracy:

| comparison | diff (pts) | t | p |
|---|---:|---:|---:|
| gender_rule vs logreg | -2.89 | -3.31 | 0.002 |
| hist_gb vs logreg | +0.72 | 0.74 | 0.466 |
| hist_gb+group vs logreg | +1.65 | 1.73 | 0.090 |
| logreg+group vs logreg | +1.64 | 2.20 | 0.033 |
| random_forest vs logreg | +0.53 | 0.65 | 0.520 |
| random_forest+group vs logreg | +2.70 | 2.77 | 0.008 |
| soft_vote vs logreg | +1.02 | 1.86 | 0.068 |
| soft_vote+group vs logreg | +2.52 | 2.98 | 0.004 |
| svm_rbf vs logreg | -0.41 | -0.47 | 0.643 |
| svm_rbf+group vs logreg | +2.14 | 2.11 | 0.040 |
| xgboost vs logreg | +0.67 | 0.85 | 0.401 |
| xgboost+group vs logreg | +1.68 | 1.53 | 0.132 |
| logreg: +group vs without | +1.64 | 2.20 | 0.033 |
| svm_rbf: +group vs without | +2.55 | 3.65 | 0.001 |
| random_forest: +group vs without | +2.17 | 3.75 | 0.000 |
| hist_gb: +group vs without | +0.93 | 1.09 | 0.282 |
| xgboost: +group vs without | +1.01 | 1.15 | 0.255 |
| soft_vote: +group vs without | +1.50 | 1.98 | 0.054 |

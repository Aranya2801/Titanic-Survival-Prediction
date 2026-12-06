# Experiment 3: train on Kaggle's 891, score on the hidden 418

| model | CV on 891 % | hidden 418 % | bootstrap 95% CI | AUC on 418 | CV minus test (pts) |
|---|---:|---:|---|---:|---:|
| svm_rbf+group | 83.9 | 79.4 | 75.4 to 83.3 | 0.814 | +4.4 |
| random_forest+group | 83.8 | 78.0 | 74.2 to 81.8 | 0.844 | +5.8 |
| svm_rbf | 82.6 | 77.8 | 73.7 to 81.8 | 0.804 | +4.9 |
| random_forest | 82.9 | 77.5 | 73.4 to 81.3 | 0.824 | +5.4 |
| soft_vote+group | 84.4 | 77.5 | 73.4 to 81.3 | 0.846 | +6.8 |
| logreg+group | 83.1 | 77.3 | 73.2 to 81.1 | 0.838 | +5.8 |
| xgboost+group | 84.5 | 76.8 | 72.5 to 80.9 | 0.836 | +7.7 |
| logreg | 82.5 | 76.6 | 72.5 to 80.4 | 0.820 | +5.9 |
| gender_rule | 78.7 | 76.6 | 72.2 to 80.6 | 0.747 | +2.1 |
| hist_gb+group | 83.8 | 76.6 | 72.5 to 80.4 | 0.831 | +7.2 |
| xgboost | 83.2 | 75.4 | 71.1 to 79.2 | 0.814 | +7.8 |
| soft_vote | 84.0 | 75.1 | 70.8 to 79.2 | 0.823 | +8.9 |
| hist_gb | 83.0 | 74.4 | 70.1 to 78.5 | 0.817 | +8.6 |

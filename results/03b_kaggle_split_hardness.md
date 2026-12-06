# Experiment 3b: the Kaggle split vs 200 random splits of the same size

| model | Kaggle 418 % | random splits: mean % | 2.5-97.5 pct range | share of random splits scoring lower |
|---|---:|---:|---|---:|
| gender_rule | 76.6 | 77.8 | 74.9 to 80.6 | 17.0% |
| logreg+group | 77.3 | 81.7 | 78.7 to 84.7 | 0.0% |
| xgboost+group | 76.8 | 82.3 | 78.7 to 84.9 | 0.0% |

Composition of the two Kaggle parts:

| | train 891 | hidden 418 |
|---|---:|---:|
| survival rate | 38.4% | 37.8% |
| female | 35.2% | 36.4% |
| 3rd class | 55.1% | 52.2% |
| women who died | 9.1% | 11.0% |
| men who survived | 12.2% | 12.4% |

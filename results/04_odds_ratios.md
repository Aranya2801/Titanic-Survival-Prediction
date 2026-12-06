# Experiment 4: logistic regression odds ratios (n = 1309)

Pseudo R^2 (McFadden) = 0.368

| term | odds ratio | 95% CI | p |
|---|---:|---|---:|
| C(pclass)[T.2] | 0.49 | 0.15 to 1.68 | 0.259 |
| C(pclass)[T.3] | 0.05 | 0.02 to 0.17 | 1.14e-06 |
| adult_male | 0.01 | 0.01 to 0.04 | 9.71e-18 |
| C(pclass)[T.2]:adult_male | 0.62 | 0.18 to 2.18 | 0.456 |
| C(pclass)[T.3]:adult_male | 9.09 | 3.22 to 25.67 | 3.13e-05 |
| is_child | 0.79 | 0.39 to 1.59 | 0.505 |
| age | 0.97 | 0.96 to 0.99 | 0.00182 |
| family_size | 0.75 | 0.66 to 0.85 | 8.35e-06 |
| log_fare_pp | 1.11 | 0.75 to 1.62 | 0.609 |
| has_cabin | 2.34 | 1.31 to 4.20 | 0.00415 |
| age_missing | 0.88 | 0.60 to 1.27 | 0.49 |

Model-predicted survival for typical passengers:

| class | adult woman (30) | adult man (30) | child (6) |
|---|---:|---:|---:|
| 1 | 98% | 47% | 97% |
| 2 | 92% | 10% | 88% |
| 3 | 55% | 14% | 43% |

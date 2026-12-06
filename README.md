# Titanic survival, re-evaluated

[![tests](https://github.com/Aranya2801/Titanic-Survival-Prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/Aranya2801/Titanic-Survival-Prediction/actions/workflows/tests.yml)

Almost everyone in ML has done the Titanic problem once. I wanted to go back to it and ask
questions the usual notebook skips. How much of the reported accuracy is noise? How much is
leakage? And what score would a model actually get on Kaggle's hidden test set?

The trick that makes this possible: the Kaggle data is a subset of the public titanic3
passenger list, which has outcomes for all 1,309 passengers. So I can use every labelled
row for cross-validation, and I can also rebuild Kaggle's exact 891/418 split and score
models on the 418 passengers whose labels Kaggle hides.

## Main findings

1. Model choice barely matters. Logistic regression, SVM, random forest, two gradient
   boosting libraries and a soft-voting ensemble all land between 80.5% and 83.6% CV accuracy.
   With 1,309 rows a 95% interval is about ±2 points wide, so most of these gaps are noise.
2. The one feature that helps is ticket-group survival (how the other people on your
   ticket fared). Added the leakage-safe way, it improves every model by 1 to 2.5 points, and
   for logistic regression, SVM and random forest the gain is significant under a corrected t-test.
3. Leakage makes a much bigger difference than any model. Computing that same group
   feature with a plain `groupby().mean()` (which includes the passenger's own outcome)
   gives 98.7% CV accuracy. Using the `boat` column gives 97.6%. Neither number means anything.
4. CV on Kaggle's 891 rows overestimates the hidden-test score by 4 to 9 points. The
   gender-only rule scores 76.6% on the hidden 418, the same as Kaggle's public
   `gender_submission` score (0.76555), which confirms the split is rebuilt correctly.
   The best real model reaches 79.4%.
5. Kaggle's hidden test set is unusually hard. Across 200 random 891/418 splits of the same
   passengers, logistic regression and XGBoost with group features never scored as low as they
   do on the real split. The gender rule's score on the real split is ordinary (17th percentile).
   So the problem is specific to the extra signal the models learn beyond sex.
6. Tuning and more data don't help much. Nested hyperparameter search adds 0.6 points
   (p = 0.45). Learning curves for plain logistic regression are flat after about 500 passengers.

## Data

`data/titanic3.csv`: 1,309 passengers, 500 survivors, compiled by Thomas Cason from
Encyclopedia Titanica and distributed by Frank Harrell (Vanderbilt Biostatistics). Details
and column notes are in [data/README.md](data/README.md).

`boat` and `body` were recorded after the sinking and give the label away. They are dropped
in `load_titanic3()` and only come back in experiment 2, on purpose.

## Method

Features (`src/titanic/features.py`):

- title from the name (Mr, Mrs, Miss, Master, Officer, Noble), mapped from 18 raw titles
- age, imputed with the median age for that title; a flag marks imputed ages
- family size, travelling alone, ticket group size
- fare per person (fare is per ticket in the raw data), log-transformed
- deck letter and whether a cabin is recorded, port of embarkation
- optional ticket-group survival: survival rate of the *other* passengers on the same ticket

Everything that depends on other rows (title medians, group survival) is learned inside
`fit`, so it only sees the training fold. The group transformer stores per-ticket label sums
and subtracts the passenger's own label when that passenger was in the fit data. The tests in
`tests/test_features.py` check this, including that flipping a passenger's own label leaves
their feature unchanged.

Evaluation (`src/titanic/evaluation.py`): 10-fold stratified CV repeated 5 times, the same
folds for every model. Intervals and model comparisons use the corrected resampled t-test of
Nadeau and Bengio (2003). A plain paired t-test on CV folds treats the folds as independent
when their training sets overlap by about 89%, and that makes it far too optimistic.

Models (`src/titanic/models.py`): gender rule, logistic regression, RBF SVM (Platt-scaled),
random forest, sklearn HistGradientBoosting, XGBoost, and a soft vote of LR + RF + XGBoost.
Hyperparameters are set by hand to conservative values; experiment 5 checks what tuning adds.

## Results

### 1. Model comparison (all 1,309 passengers)

| model | accuracy % | 95% CI | ROC-AUC | Brier |
|---|---:|---|---:|---:|
| random forest + group | 83.6 | 81.4 to 85.8 | 0.887 | 0.122 |
| soft vote + group | 83.4 | 81.2 to 85.6 | 0.890 | 0.120 |
| SVM + group | 83.0 | 80.9 to 85.1 | 0.869 | 0.138 |
| XGBoost + group | 82.6 | 80.5 to 84.7 | 0.888 | 0.123 |
| HistGB + group | 82.5 | 80.6 to 84.5 | 0.885 | 0.124 |
| logistic regression + group | 82.5 | 80.2 to 84.9 | 0.879 | 0.127 |
| XGBoost | 81.6 | 79.6 to 83.5 | 0.871 | 0.132 |
| random forest | 81.4 | 79.3 to 83.5 | 0.869 | 0.133 |
| logistic regression | 80.9 | 78.7 to 83.1 | 0.853 | 0.140 |
| gender rule | 78.0 | 75.8 to 80.2 | 0.761 | 0.170 |

Full table and all pairwise tests: [results/01_model_comparison.md](results/01_model_comparison.md).

![model comparison](figures/01_model_comparison.png)

### 2. Leakage

| setup | logistic regression | XGBoost |
|---|---:|---:|
| clean features | 80.9 | 81.6 |
| + group survival, learned per fold | 82.5 | 82.6 |
| + group survival, leave-one-out, precomputed on all data | 82.5 | 82.8 |
| + group survival via `groupby().mean()` (own label included) | 98.7 | 98.5 |
| + "had a lifeboat" | 97.6 | 97.3 |

One result surprised me. Precomputing the leave-one-out version on the full dataset before
CV (row 3) barely inflates the score. Most of the damage comes from letting a passenger's own
label into their feature. For the 700-odd passengers travelling alone, the `groupby` version
is simply their label.

![leakage](figures/02_leakage.png)

### 3. What the models would score on Kaggle's hidden test set

Trained on the 891 Kaggle training rows only, scored on the 418 hidden rows. Nothing was
submitted, and the 418 labels played no part in any modelling decision.

| model | CV on 891 % | hidden 418 % | bootstrap 95% CI |
|---|---:|---:|---|
| SVM + group | 83.9 | 79.4 | 75.4 to 83.3 |
| random forest + group | 83.8 | 78.0 | 74.2 to 81.8 |
| logistic regression + group | 83.1 | 77.3 | 73.2 to 81.1 |
| XGBoost + group | 84.5 | 76.8 | 72.5 to 80.9 |
| gender rule | 78.7 | 76.6 | 72.2 to 80.6 |
| XGBoost | 83.2 | 75.4 | 71.1 to 79.2 |

The model with the best CV score (XGBoost + group) is one of the worst on the hidden set, and
the intervals on 418 rows are 8 points wide. Picking a model by its CV score on 891 rows is
close to a coin flip here.

![cv vs hidden](figures/03_cv_vs_hidden_test.png)

To check whether the CV estimate is biased or the split is unlucky, I drew 200 random splits
of the same sizes ([results/03b_kaggle_split_hardness.md](results/03b_kaggle_split_hardness.md)):

| model | real split % | random splits, mean % | random splits, 95% range |
|---|---:|---:|---|
| gender rule | 76.6 | 77.8 | 74.9 to 80.6 |
| logistic regression + group | 77.3 | 81.7 | 78.7 to 84.7 |
| XGBoost + group | 76.8 | 82.3 | 78.7 to 84.9 |

On random splits the CV estimate is about right. The real split is the outlier. The hidden set
has slightly more women who died (11.0% vs 9.1% of passengers). Women who died and men who
lived make up 77 of logistic regression's 95 errors on the hidden set, but a 2-point shift in
one group does not explain a 5-point drop on its own. I don't know
how Kaggle drew the split, so I'm leaving the cause open.

![split hardness](figures/03b_kaggle_split_hardness.png)

### 4. What the models learn

A logistic regression in statsmodels with a class × adult-male interaction
([results/04_odds_ratios.md](results/04_odds_ratios.md)) puts numbers on "women and children
first". Predicted survival for a 30-year-old travelling alone, and for a 6-year-old in a
family of four:

| class | woman | man | child |
|---|---:|---:|---:|
| 1st | 98% | 47% | 97% |
| 2nd | 92% | 10% | 88% |
| 3rd | 55% | 14% | 43% |

The rule held in 1st and 2nd class and largely broke down in 3rd, where a woman's chance was
about a coin toss. The 3rd-class × adult-male interaction has an odds ratio of 9.1 (95% CI
3.2 to 25.7): being an adult man cost far less in 3rd class, because almost everyone there
died. Larger families did worse (odds ratio 0.75 per extra member). Once class and cabin are in
the model, fare adds nothing.

![survival by class](figures/04_survival_by_class.png)

SHAP values for XGBoost + group agree. Sex, the group survival rate and the "Mr" title carry
most of the signal, then fare and age.

![shap](figures/04_shap_summary.png)

Out-of-fold probabilities are reasonably well calibrated for all three models
(`figures/04_calibration.png`), so the probabilities can be read as probabilities and not only
as rankings.

### 5. Does tuning help?

Nested CV for XGBoost + group: a 30-candidate randomised search inside each of 10 outer folds.

| setup | outer accuracy % | ROC-AUC |
|---|---:|---:|
| fixed hand-set parameters | 83.3 | 0.888 |
| nested random search | 83.9 | 0.888 |

+0.6 points, corrected p = 0.45. Not worth the compute.

### 6. Would more data help?

![learning curve](figures/06_learning_curve.png)

Logistic regression stops improving at around 500 training passengers. The group-feature
models keep rising slowly, which makes sense because more training rows mean more passengers
with a known ticket mate. So more real passengers would help a little through that one
feature. Synthetic passengers would not, since they can't contain ticket mates who weren't on
the ship.

## Running it

```bash
git clone https://github.com/Aranya2801/Titanic-Survival-Prediction.git
cd Titanic-Survival-Prediction
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt

pytest -q                       # 9 tests, a few seconds
python run_all.py               # all experiments, 10 to 20 minutes on a laptop
python run_all.py 02 03         # only some of them
```

Each script in `experiments/` writes a markdown table and a CSV to `results/` and its plots
to `figures/`. Fixed seeds everywhere, so reruns should reproduce the numbers above up to
small differences between library versions.

## Layout

```
data/            titanic3.csv and the keys of Kaggle's 891 training passengers
src/titanic/     data loading, features, models, evaluation
experiments/     one script per experiment, numbered as in this README
results/         tables (md + csv) produced by the experiments
figures/         plots produced by the experiments
tests/           unit tests, mostly for the leakage-safe features
```

## Limitations

- 1,309 passengers is small. I report intervals everywhere, and they are wide.
- The crew (about 900 people) is not in titanic3, so none of this applies to them.
- Ticket number is a rough proxy for a travel group. Families sometimes bought separate
  tickets, and unrelated people sometimes shared one.
- Hyperparameters were set by hand. Experiment 5 suggests this costs little, but I only
  checked it for XGBoost.

## References

- Nadeau, C. and Bengio, Y. (2003). Inference for the generalization error. *Machine Learning*, 52(3), 239-281.
- Kaufman, S., Rosset, S., Perlich, C. and Stitelman, O. (2012). Leakage in data mining: formulation, detection, and avoidance. *ACM TKDD*, 6(4).
- Lundberg, S. and Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
- Harrell, F. titanic3 dataset, Vanderbilt University Department of Biostatistics.

## License

MIT. See [LICENSE](LICENSE).

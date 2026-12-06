"""Experiment 5: is hyperparameter tuning worth it here?

Nested CV for XGBoost (with group features): an inner 3-fold randomised
search picks the parameters on each outer training fold, and the outer
10-fold split scores the result. Compared on the same outer folds against
the fixed parameters in models.py.
"""
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

from _common import RESULTS, pct, write_md
from titanic.data import load_titanic3, xy
from titanic.evaluation import corrected_ttest, score
from titanic.models import make_model

df = load_titanic3()
X, y = xy(df)

space = {
    "clf__n_estimators": randint(100, 600),
    "clf__max_depth": randint(2, 7),
    "clf__learning_rate": loguniform(0.01, 0.3),
    "clf__subsample": uniform(0.6, 0.4),
    "clf__colsample_bytree": uniform(0.5, 0.5),
    "clf__min_child_weight": randint(1, 10),
    "clf__reg_lambda": loguniform(0.1, 10),
}

outer = StratifiedKFold(10, shuffle=True, random_state=7)
rows, chosen = [], []
for i, (tr, te) in enumerate(outer.split(X, y)):
    base = make_model("xgboost", group=True)
    fixed = clone(base).fit(X.iloc[tr], y[tr])
    search = RandomizedSearchCV(
        clone(base), space, n_iter=30, cv=StratifiedKFold(3, shuffle=True, random_state=i),
        scoring="accuracy", random_state=i, n_jobs=-1,
    ).fit(X.iloc[tr], y[tr])
    for label, m in (("fixed", fixed), ("nested search", search.best_estimator_)):
        p = m.predict_proba(X.iloc[te])[:, 1]
        rows.append({"fold": i, "setup": label, **score(y[te], p)})
    chosen.append({k.replace("clf__", ""): v for k, v in search.best_params_.items()}
                  | {"inner_cv_acc": search.best_score_})
    print(f"fold {i}: inner best {search.best_score_:.3f}")

res = pd.DataFrame(rows)
res.to_csv(RESULTS / "05_nested_folds.csv", index=False)
pd.DataFrame(chosen).to_csv(RESULTS / "05_chosen_params.csv", index=False)

a = res[res.setup == "nested search"].accuracy.to_numpy()
b = res[res.setup == "fixed"].accuracy.to_numpy()
d, t, p = corrected_ttest(a, b)
inner = np.mean([c["inner_cv_acc"] for c in chosen])
lines = [
    "# Experiment 5: nested tuning for XGBoost (+group), 10 outer folds", "",
    "| setup | outer accuracy % | ROC-AUC |", "|---|---:|---:|",
]
for s, g in res.groupby("setup"):
    lines.append(f"| {s} | {pct(g.accuracy.mean())} | {g.roc_auc.mean():.3f} |")
lines += [
    "",
    f"Difference (nested - fixed): {100 * d:+.2f} pts, corrected t = {t:.2f}, p = {p:.3f}.",
    f"Mean best inner-CV accuracy across folds: {pct(inner)}%. The inner score is what you see "
    "if you report the search result directly; only the outer score is an honest estimate.",
]
write_md(RESULTS / "05_nested_tuning.md", lines)

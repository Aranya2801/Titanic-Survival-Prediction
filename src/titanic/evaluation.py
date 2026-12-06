"""Repeated cross-validation and the corrected resampled t-test.

With 1,309 rows a single 80/20 split has a standard error of about 2.6
accuracy points, which is bigger than most of the differences people argue
about on the Kaggle forums. So every number here comes from 10-fold CV
repeated 5 times, and model comparisons use the Nadeau & Bengio (2003)
correction, because plain t-tests on overlapping CV folds are far too
optimistic.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

N_SPLITS, N_REPEATS = 10, 5


def score(y, p):
    return {
        "accuracy": accuracy_score(y, (p >= 0.5).astype(int)),
        "roc_auc": roc_auc_score(y, p),
        "brier": brier_score_loss(y, p),
        "log_loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)),
    }


def repeated_cv(model, X, y, n_splits=N_SPLITS, n_repeats=N_REPEATS, seed=42):
    """Per-fold scores. Same seed => same folds for every model (paired test)."""
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    rows = []
    for i, (tr, te) in enumerate(cv.split(X, y)):
        m = clone(model).fit(X.iloc[tr], y[tr])
        p = m.predict_proba(X.iloc[te])[:, 1]
        rows.append({"fold": i, **score(y[te], p)})
    return pd.DataFrame(rows)


def summarise(folds, n_train_frac=None):
    """Mean, SD and a corrected 95% interval for each metric."""
    k = N_SPLITS
    test_train_ratio = 1 / (k - 1) if n_train_frac is None else n_train_frac
    out = {}
    for col in ["accuracy", "roc_auc", "brier", "log_loss"]:
        v = folds[col].to_numpy()
        n = len(v)
        se = np.sqrt((1 / n + test_train_ratio) * v.var(ddof=1))
        t = stats.t.ppf(0.975, n - 1)
        out[col] = v.mean()
        out[col + "_sd"] = v.std(ddof=1)
        out[col + "_lo"] = v.mean() - t * se
        out[col + "_hi"] = v.mean() + t * se
    return out


def corrected_ttest(a, b, k=N_SPLITS):
    """Nadeau & Bengio corrected resampled t-test on paired fold scores.

    Returns (mean difference a-b, t statistic, two-sided p-value).
    """
    d = np.asarray(a) - np.asarray(b)
    n = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return d.mean(), np.nan, 1.0
    t = d.mean() / np.sqrt((1 / n + 1 / (k - 1)) * var)
    p = 2 * stats.t.sf(abs(t), n - 1)
    return d.mean(), t, p

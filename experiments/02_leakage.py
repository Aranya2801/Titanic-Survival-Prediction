"""Experiment 2: how much can leakage inflate a Titanic score?

Four versions of the same XGBoost and logistic regression models:

  clean        passenger features only
  group (oof)  + ticket-group survival rate, learned inside each training fold
  group (loo, precomputed)
               + the same leave-one-out rate, but computed once on the whole
               dataset before cross-validation
  group (incl. self)
               + ticket survival rate computed with a plain groupby mean, so
               each passenger's own outcome is part of their feature. This is
               the version that shows up in a lot of public notebooks.
  boat         + "was assigned a lifeboat", a column recorded after the sinking

The last three are mistakes of different sizes. The point is to show how big the mistake looks.
"""
import pandas as pd

from _common import FIGURES, RESULTS, pct, plt, write_md
from titanic.data import load_titanic3, xy
from titanic.evaluation import corrected_ttest, repeated_cv, summarise
from titanic.features import GroupSurvival
from titanic.models import make_model

df = load_titanic3(keep_leaky=True)
X, y = xy(df)

# leaky group rate: leave-one-out over all 1,309 labels, so the rate for a
# test-fold passenger includes the outcomes of ticket mates in the same test fold
leak = GroupSurvival().fit(X, y).transform(X)
X["leak_grp_surv"] = leak["grp_surv"]
X["leak_grp_known"] = leak["grp_known"]
X_leak_group = X.drop(columns=["boat", "body", "home.dest"])

# the groupby-mean version: own label included
X_self = X.drop(columns=["leak_grp_surv", "leak_grp_known", "boat", "body", "home.dest"]).copy()
X_self["leak_grp_surv"] = pd.Series(y).groupby(X["ticket"].to_numpy()).transform("mean").to_numpy()

X_boat = X.drop(columns=["leak_grp_surv", "leak_grp_known", "body", "home.dest"]).copy()
X_boat["leak_boat"] = X_boat.pop("boat").notna().astype(int)

X_clean = X.drop(columns=["leak_grp_surv", "leak_grp_known", "boat", "body", "home.dest"])

setups = [
    ("clean", X_clean, False),
    ("group (oof)", X_clean, True),
    ("group (loo, precomputed)", X_leak_group, False),
    ("group (incl. self)", X_self, False),
    ("boat column", X_boat, False),
]

rows, folds = [], {}
for model in ("logreg", "xgboost"):
    for label, Xs, group in setups:
        print("running", model, label)
        f = repeated_cv(make_model(model, group=group), Xs, y)
        folds[(model, label)] = f["accuracy"].to_numpy()
        rows.append({"model": model, "setup": label, **summarise(f)})

res = pd.DataFrame(rows)
res.to_csv(RESULTS / "02_leakage.csv", index=False)

lines = ["# Experiment 2: leakage", "",
         "| model | setup | accuracy % | 95% CI | ROC-AUC | vs clean (pts) | p |",
         "|---|---|---:|---|---:|---:|---:|"]
for r in res.itertuples():
    d, _, p = corrected_ttest(folds[(r.model, r.setup)], folds[(r.model, "clean")])
    ptxt = "" if r.setup == "clean" else f"{p:.3g}"
    lines.append(f"| {r.model} | {r.setup} | {pct(r.accuracy)} | {pct(r.accuracy_lo)} to "
                 f"{pct(r.accuracy_hi)} | {r.roc_auc:.3f} | {100 * d:+.2f} | {ptxt} |")
write_md(RESULTS / "02_leakage.md", lines)

fig, ax = plt.subplots(figsize=(8, 3.8))
w = 0.38
for i, model in enumerate(("logreg", "xgboost")):
    sub = res[res.model == model]
    xs = [j + (i - 0.5) * w for j in range(len(sub))]
    ax.bar(xs, 100 * sub["accuracy"], width=w, label=model)
    for x, v in zip(xs, sub["accuracy"]):
        ax.text(x, 100 * v + 0.3, pct(v), ha="center", fontsize=7)
ax.set_xticks(range(len(setups)), [s[0].replace(" (", "\n(") for s in setups])
ax.set_ylim(75, 100)
ax.set_ylabel("CV accuracy (%)")
ax.set_title("Same model, same folds, different amounts of cheating")
ax.legend(frameon=False)
fig.savefig(FIGURES / "02_leakage.png")

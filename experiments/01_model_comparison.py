"""Experiment 1: how do the usual models compare once the noise is measured?

All 1,309 passengers, 10-fold CV repeated 5 times (50 fits per model),
every model on the same folds. Each model is run twice: with the plain
passenger features, and with the leakage-safe ticket-group survival rate.
"""
import pandas as pd

from _common import FIGURES, RESULTS, pct, plt, write_md
from titanic.data import load_titanic3, xy
from titanic.evaluation import corrected_ttest, repeated_cv, summarise
from titanic.models import MODEL_NAMES, make_model

df = load_titanic3()
X, y = xy(df)

folds, rows = [], []
for name in MODEL_NAMES:
    for group in (False, True):
        if name == "gender_rule" and group:
            continue
        label = f"{name}+group" if group else name
        print("running", label)
        f = repeated_cv(make_model(name, group=group), X, y)
        f["model"] = label
        folds.append(f)
        rows.append({"model": label, **summarise(f)})

folds = pd.concat(folds, ignore_index=True)
folds.to_csv(RESULTS / "01_cv_folds.csv", index=False)
summary = pd.DataFrame(rows).sort_values("accuracy", ascending=False)
summary.to_csv(RESULTS / "01_model_comparison.csv", index=False)

# significance: every model against plain logistic regression, and each
# model with vs without the group feature
acc = folds.pivot(index="fold", columns="model", values="accuracy")
tests = []
for m in acc.columns:
    if m != "logreg":
        d, t, p = corrected_ttest(acc[m], acc["logreg"])
        tests.append({"comparison": f"{m} vs logreg", "diff_pts": 100 * d, "t": t, "p": p})
for name in MODEL_NAMES[1:]:
    d, t, p = corrected_ttest(acc[f"{name}+group"], acc[name])
    tests.append({"comparison": f"{name}: +group vs without", "diff_pts": 100 * d, "t": t, "p": p})
tests = pd.DataFrame(tests)
tests.to_csv(RESULTS / "01_significance.csv", index=False)

lines = [
    "# Experiment 1: model comparison (5 x 10-fold CV, n = 1309)",
    "",
    "| model | accuracy % | 95% CI | ROC-AUC | Brier |",
    "|---|---:|---|---:|---:|",
]
for r in summary.itertuples():
    lines.append(f"| {r.model} | {pct(r.accuracy)} | {pct(r.accuracy_lo)} to {pct(r.accuracy_hi)} "
                 f"| {r.roc_auc:.3f} | {r.brier:.3f} |")
lines += ["", "Corrected resampled t-test (Nadeau & Bengio), accuracy:", "",
          "| comparison | diff (pts) | t | p |", "|---|---:|---:|---:|"]
for r in tests.itertuples():
    lines.append(f"| {r.comparison} | {r.diff_pts:+.2f} | {r.t:.2f} | {r.p:.3f} |")
write_md(RESULTS / "01_model_comparison.md", lines)

# figure: accuracy with corrected CIs
s = summary.sort_values("accuracy")
fig, ax = plt.subplots(figsize=(6.5, 4.5))
colors = ["#c44e52" if "+group" in m else "#4c72b0" for m in s["model"]]
ax.errorbar(100 * s["accuracy"], range(len(s)),
            xerr=[100 * (s["accuracy"] - s["accuracy_lo"]), 100 * (s["accuracy_hi"] - s["accuracy"])],
            fmt="none", ecolor="grey", capsize=3)
ax.scatter(100 * s["accuracy"], range(len(s)), c=colors, zorder=3)
ax.set_yticks(range(len(s)), s["model"])
ax.set_xlabel("accuracy (%), mean of 50 folds with corrected 95% CI")
ax.set_title("Most of the gap is inside the noise")
fig.savefig(FIGURES / "01_model_comparison.png")

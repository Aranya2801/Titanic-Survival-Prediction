"""Experiment 3: what would these models really score on Kaggle's hidden test set?

Kaggle hides the labels of 418 passengers. titanic3 has them, so I can
train on exactly the 891 Kaggle training rows and score on the 418.
This is only an evaluation; nothing here was submitted to the leaderboard,
and the 418 labels were never used for any modelling choice.

For each model I compare three numbers:
  * the 5 x 10 CV estimate you would get on the 891 rows
  * the true accuracy on the 418 hidden rows (with a bootstrap 95% CI)
"""
import numpy as np
import pandas as pd

from _common import FIGURES, RESULTS, pct, plt, write_md
from titanic.data import kaggle_split, load_titanic3, xy
from titanic.evaluation import repeated_cv, score, summarise
from titanic.models import MODEL_NAMES, make_model

df = load_titanic3()
is_train = kaggle_split(df)
assert is_train.sum() == 891
Xtr, ytr = xy(df[is_train].reset_index(drop=True))
Xte, yte = xy(df[~is_train].reset_index(drop=True))

rng = np.random.default_rng(0)
boot_idx = [rng.integers(0, len(yte), len(yte)) for _ in range(2000)]

rows = []
for name in MODEL_NAMES:
    for group in (False, True):
        if name == "gender_rule" and group:
            continue
        label = f"{name}+group" if group else name
        print("running", label)
        cv = summarise(repeated_cv(make_model(name, group=group), Xtr, ytr))
        m = make_model(name, group=group).fit(Xtr, ytr)
        p = m.predict_proba(Xte)[:, 1]
        hit = ((p >= 0.5).astype(int) == yte)
        boots = [hit[i].mean() for i in boot_idx]
        rows.append({
            "model": label, "cv_accuracy": cv["accuracy"],
            "test_accuracy": hit.mean(),
            "test_lo": np.percentile(boots, 2.5), "test_hi": np.percentile(boots, 97.5),
            "test_auc": score(yte, p)["roc_auc"],
        })

res = pd.DataFrame(rows).sort_values("test_accuracy", ascending=False)
res["gap"] = res["cv_accuracy"] - res["test_accuracy"]
res.to_csv(RESULTS / "03_kaggle_split.csv", index=False)

lines = ["# Experiment 3: train on Kaggle's 891, score on the hidden 418", "",
         "| model | CV on 891 % | hidden 418 % | bootstrap 95% CI | AUC on 418 | CV minus test (pts) |",
         "|---|---:|---:|---|---:|---:|"]
for r in res.itertuples():
    lines.append(f"| {r.model} | {pct(r.cv_accuracy)} | {pct(r.test_accuracy)} | "
                 f"{pct(r.test_lo)} to {pct(r.test_hi)} | {r.test_auc:.3f} | {100 * r.gap:+.1f} |")
write_md(RESULTS / "03_kaggle_split.md", lines)

fig, ax = plt.subplots(figsize=(5, 5))
ax.scatter(100 * res.cv_accuracy, 100 * res.test_accuracy)
for r in res.itertuples():
    ax.annotate(r.model, (100 * r.cv_accuracy, 100 * r.test_accuracy), fontsize=7,
                xytext=(3, 3), textcoords="offset points")
lo, hi = 75, 86
ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
ax.set_xlim(lo, hi)
ax.set_ylim(lo, hi)
ax.set_xlabel("CV accuracy on the 891 (%)")
ax.set_ylabel("accuracy on the hidden 418 (%)")
ax.set_title("CV estimate vs the real test set")
fig.savefig(FIGURES / "03_cv_vs_hidden_test.png")

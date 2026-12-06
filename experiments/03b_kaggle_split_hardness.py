"""Experiment 3b: is Kaggle's hidden test set unusually hard?

Experiment 3 showed every model scoring 4-9 points lower on the hidden 418
than its CV estimate on the 891. Either the CV estimate is biased, or this
particular split is an unlucky one. To tell them apart I draw 200 random
891/418 splits of the same 1,309 passengers (stratified on survival, same
sizes as Kaggle) and see where the real split falls in that distribution.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from _common import FIGURES, RESULTS, pct, plt, write_md
from titanic.data import kaggle_split, load_titanic3, xy
from titanic.models import make_model

df = load_titanic3()
X, y = xy(df)
is_train = kaggle_split(df)
models = ["gender_rule", "logreg+group", "xgboost+group"]


def fit_score(label, tr, te):
    name, group = label.replace("+group", ""), label.endswith("+group")
    m = make_model(name, group=group).fit(X.iloc[tr], y[tr])
    return float((m.predict(X.iloc[te]) == y[te]).mean())


tr_k, te_k = np.where(is_train)[0], np.where(~is_train)[0]
kaggle = {m: fit_score(m, tr_k, te_k) for m in models}

splitter = StratifiedShuffleSplit(n_splits=200, test_size=418, random_state=11)
rows = []
for i, (tr, te) in enumerate(splitter.split(X, y)):
    rows.append({"split": i, **{m: fit_score(m, tr, te) for m in models}})
rand = pd.DataFrame(rows)
rand.to_csv(RESULTS / "03b_random_splits.csv", index=False)

lines = ["# Experiment 3b: the Kaggle split vs 200 random splits of the same size", "",
         "| model | Kaggle 418 % | random splits: mean % | 2.5-97.5 pct range | "
         "share of random splits scoring lower |",
         "|---|---:|---:|---|---:|"]
for m in models:
    v = rand[m]
    lines.append(f"| {m} | {pct(kaggle[m])} | {pct(v.mean())} | {pct(v.quantile(.025))} to "
                 f"{pct(v.quantile(.975))} | {100 * (v < kaggle[m]).mean():.1f}% |")

# a simple look at *why*: who is in the hidden set?
te = df[~is_train]
tr = df[is_train]
lines += ["", "Composition of the two Kaggle parts:", "",
          "| | train 891 | hidden 418 |", "|---|---:|---:|"]
for lab, f in [("survival rate", lambda d: d.survived.mean()),
               ("female", lambda d: (d.sex == "female").mean()),
               ("3rd class", lambda d: (d.pclass == 3).mean()),
               ("women who died", lambda d: ((d.sex == "female") & (d.survived == 0)).mean()),
               ("men who survived", lambda d: ((d.sex == "male") & (d.survived == 1)).mean())]:
    lines.append(f"| {lab} | {pct(f(tr))}% | {pct(f(te))}% |")
write_md(RESULTS / "03b_kaggle_split_hardness.md", lines)

fig, axes = plt.subplots(1, len(models), figsize=(10, 3), sharey=True)
for ax, m in zip(axes, models):
    ax.hist(100 * rand[m], bins=20, color="#8da0cb")
    ax.axvline(100 * kaggle[m], color="#c44e52", lw=2, label="Kaggle split")
    ax.set_title(m)
    ax.set_xlabel("accuracy on 418 (%)")
axes[0].set_ylabel("random splits")
axes[0].legend(frameon=False, fontsize=8)
fig.suptitle("The Kaggle test set sits in the hard tail", y=1.03)
fig.savefig(FIGURES / "03b_kaggle_split_hardness.png")

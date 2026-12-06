"""Experiment 6: would more data help?

An earlier version of this repo trained on 100k synthetic passengers.
Synthetic rows drawn from a model of the data cannot carry more information
than that model, so the useful question is whether the real data is the
bottleneck. If accuracy has flattened by the time we use most of the 1,309
rows, it is not.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit, learning_curve

from _common import FIGURES, RESULTS, plt, write_md
from titanic.data import load_titanic3, xy
from titanic.models import make_model

df = load_titanic3()
X, y = xy(df)
sizes = np.linspace(0.1, 1.0, 8)
cv = StratifiedShuffleSplit(n_splits=20, test_size=0.2, random_state=3)

fig, ax = plt.subplots(figsize=(5.5, 3.8))
rows = []
for name in ("logreg", "xgboost"):
    for group in (False, True):
        label = f"{name}+group" if group else name
        print("running", label)
        n, _, te = learning_curve(make_model(name, group=group), X, y, train_sizes=sizes,
                                  cv=cv, scoring="accuracy", n_jobs=-1)
        m, s = te.mean(axis=1), te.std(axis=1) / np.sqrt(te.shape[1])
        ax.plot(n, 100 * m, marker="o", ms=3, label=label)
        ax.fill_between(n, 100 * (m - s), 100 * (m + s), alpha=0.15)
        rows += [{"model": label, "n_train": int(k), "accuracy": v, "se": e} for k, v, e in zip(n, m, s)]

ax.set_xlabel("training passengers")
ax.set_ylabel("held-out accuracy (%)")
ax.set_title("Learning curves (20 random 80/20 splits)")
ax.legend(frameon=False, fontsize=8)
fig.savefig(FIGURES / "06_learning_curve.png")

res = pd.DataFrame(rows)
res.to_csv(RESULTS / "06_learning_curve.csv", index=False)
wide = res.pivot(index="n_train", columns="model", values="accuracy")
lines = ["# Experiment 6: learning curve (accuracy %, mean of 20 splits)", "",
         "| n_train | " + " | ".join(wide.columns) + " |",
         "|---:|" + "---:|" * len(wide.columns)]
for n, r in wide.iterrows():
    lines.append(f"| {n} | " + " | ".join(f"{100 * v:.1f}" for v in r) + " |")
write_md(RESULTS / "06_learning_curve.md", lines)

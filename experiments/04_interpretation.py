"""Experiment 4: what is the model actually picking up?

Three views:
  1. A plain logistic regression fitted with statsmodels, so the effects come
     with standard errors and can be read as odds ratios. This is the
     "women and children first" question in numbers.
  2. SHAP values for the XGBoost model with group features.
  3. Calibration of out-of-fold probabilities: if a model says 70%, do 70%
     of those passengers survive?
"""
import numpy as np
import pandas as pd
import shap
import statsmodels.formula.api as smf
from sklearn.calibration import calibration_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from _common import FIGURES, RESULTS, plt, write_md
from titanic.data import load_titanic3, xy
from titanic.features import FeatureUnionDF
from titanic.models import make_model

df = load_titanic3()
X, y = xy(df)

# ---------------------------------------------------------------- 0. EDA plot
feat = FeatureUnionDF().fit(X).transform(X)
eda = feat.assign(survived=y, sex=np.where(feat.sex_female == 1, "female", "male"))
eda["who"] = np.where(eda.is_child == 1, "child (<14)", np.where(eda.sex == "female", "woman", "man"))
tab = eda.pivot_table(index="pclass", columns="who", values="survived", aggfunc="mean")
cnt = eda.pivot_table(index="pclass", columns="who", values="survived", aggfunc="size")
fig, ax = plt.subplots(figsize=(6, 3.6))
w = 0.27
for i, col in enumerate(["woman", "child (<14)", "man"]):
    xs = np.arange(3) + (i - 1) * w
    ax.bar(xs, 100 * tab[col], width=w, label=col)
    for x, v, n in zip(xs, tab[col], cnt[col]):
        ax.text(x, 100 * v + 1.5, f"n={n}", ha="center", fontsize=7)
ax.set_xticks(range(3), ["1st class", "2nd class", "3rd class"])
ax.set_ylabel("survived (%)")
ax.set_ylim(0, 105)
ax.legend(frameon=False)
ax.set_title("Survival by class: women, children (<14), adult men")
fig.savefig(FIGURES / "04_survival_by_class.png")
plt.close(fig)

# --------------------------------------------------------- 1. odds ratios
d = eda.copy()
d["adult_male"] = (d.who == "man").astype(int)
d["pclass"] = d["pclass"].astype("category")
formula = ("survived ~ C(pclass) * adult_male + is_child + age + family_size"
           " + log_fare_pp + has_cabin + age_missing")
fit = smf.logit(formula, data=d).fit(disp=0)
ci = fit.conf_int()
orr = pd.DataFrame({
    "odds_ratio": np.exp(fit.params), "lo": np.exp(ci[0]), "hi": np.exp(ci[1]), "p": fit.pvalues,
}).drop(index="Intercept")
orr.to_csv(RESULTS / "04_odds_ratios.csv")

lines = ["# Experiment 4: logistic regression odds ratios (n = 1309)", "",
         f"Pseudo R^2 (McFadden) = {fit.prsquared:.3f}", "",
         "| term | odds ratio | 95% CI | p |", "|---|---:|---|---:|"]
for term, r in orr.iterrows():
    lines.append(f"| {term} | {r.odds_ratio:.2f} | {r.lo:.2f} to {r.hi:.2f} | {r.p:.3g} |")

# predicted survival for a few typical passengers, easier to read than ORs
grid = pd.DataFrame([
    dict(pclass=c, adult_male=m, is_child=k, age=a, family_size=1 if not k else 4,
         log_fare_pp=d.log_fare_pp[d.pclass == c].median(), has_cabin=int(c == 1), age_missing=0)
    for c in (1, 2, 3) for (m, k, a) in ((0, 0, 30), (1, 0, 30), (0, 1, 6))
])
grid["pclass"] = pd.Categorical(grid["pclass"], categories=d["pclass"].cat.categories)
grid["p"] = fit.predict(grid)
lines += ["", "Model-predicted survival for typical passengers:", "",
          "| class | adult woman (30) | adult man (30) | child (6) |", "|---|---:|---:|---:|"]
for c in (1, 2, 3):
    g = grid[grid.pclass == c]["p"].to_numpy()
    lines.append(f"| {c} | {100 * g[0]:.0f}% | {100 * g[1]:.0f}% | {100 * g[2]:.0f}% |")
write_md(RESULTS / "04_odds_ratios.md", lines)

# ----------------------------------------------------------------- 2. SHAP
model = make_model("xgboost", group=True).fit(X, y)
Xt = model[:-1].transform(X)
names = model.named_steps["encode"].get_feature_names_out()
explainer = shap.TreeExplainer(model.named_steps["clf"])
sv = explainer.shap_values(Xt)
imp = pd.Series(np.abs(sv).mean(axis=0), index=names).sort_values(ascending=False)
imp.to_csv(RESULTS / "04_shap_importance.csv", header=["mean_abs_shap"])

plt.figure()
shap.summary_plot(sv, pd.DataFrame(Xt, columns=names), max_display=12, show=False)
plt.gcf().set_size_inches(7, 5)
plt.title("XGBoost + group features: SHAP values (log-odds)")
plt.savefig(FIGURES / "04_shap_summary.png")
plt.close("all")

# ----------------------------------------------------------- 3. calibration
cv = StratifiedKFold(10, shuffle=True, random_state=1)
fig, ax = plt.subplots(figsize=(4.8, 4.5))
ax.plot([0, 1], [0, 1], "k--", lw=0.8)
for name in ("logreg", "random_forest", "xgboost"):
    p = cross_val_predict(make_model(name, group=True), X, y, cv=cv, method="predict_proba")[:, 1]
    frac, mean_p = calibration_curve(y, p, n_bins=10, strategy="quantile")
    ax.plot(mean_p, frac, marker="o", ms=3, label=name)
ax.set_xlabel("predicted survival probability")
ax.set_ylabel("observed survival rate")
ax.set_title("Calibration (out-of-fold, +group)")
ax.legend(frameon=False)
fig.savefig(FIGURES / "04_calibration.png")

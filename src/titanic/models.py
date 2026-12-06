"""The models compared in the experiments.

Hyperparameters are deliberately boring: shallow trees, small learning
rates, some regularisation. I set them by hand and did not tune them on
this data. experiments/05_nested_tuning.py checks what proper nested
tuning would add.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from xgboost import XGBClassifier

from .features import FeatureUnionDF, column_encoder


class GenderRule(BaseEstimator, ClassifierMixin):
    """Women survive, men don't. The classic baseline (~78% on Kaggle)."""

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        female = X["sex"] == "female"
        # use the observed rates so predict_proba gives a sensible AUC/Brier
        self.p_female_ = float(np.mean(np.asarray(y)[female.to_numpy()]))
        self.p_male_ = float(np.mean(np.asarray(y)[~female.to_numpy()]))
        return self

    def predict_proba(self, X):
        p = np.where(X["sex"] == "female", self.p_female_, self.p_male_)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def _xgb():
    return XGBClassifier(
        n_estimators=300, max_depth=3, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=2,
        reg_lambda=1.0, eval_metric="logloss", n_jobs=1, random_state=0,
    )


def _estimators():
    return {
        "logreg": (LogisticRegression(C=0.5, max_iter=2000), True),
        # Platt scaling for SVM probabilities (SVC(probability=True) is deprecated)
        "svm_rbf": (CalibratedClassifierCV(SVC(C=1.0, gamma="scale"), ensemble=False, cv=5), True),
        "random_forest": (RandomForestClassifier(
            n_estimators=500, min_samples_leaf=3, max_features="sqrt",
            n_jobs=-1, random_state=0), False),
        "hist_gb": (HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=300,
            l2_regularization=1.0, random_state=0), False),
        "xgboost": (_xgb(), False),
    }


MODEL_NAMES = ["gender_rule", "logreg", "svm_rbf", "random_forest", "hist_gb", "xgboost", "soft_vote"]


def make_model(name, group=False):
    if name == "gender_rule":
        return GenderRule()

    if name == "soft_vote":
        est = _estimators()
        members = [(n, est[n][0]) for n in ("logreg", "random_forest", "xgboost")]
        clf, scale = VotingClassifier(members, voting="soft"), True
    else:
        clf, scale = _estimators()[name]

    return Pipeline([
        ("features", FeatureUnionDF(group=group)),
        ("encode", column_encoder(scale=scale)),
        ("clf", clf),
    ])

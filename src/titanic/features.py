"""Feature engineering.

Everything that uses information from other rows (age medians, group
survival rates) is learned in `fit`, so it only ever sees the training fold.
That is the whole point of putting it in sklearn transformers instead of
doing it once on the full dataframe.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TITLE_MAP = {
    "Mr": "Mr", "Mrs": "Mrs", "Miss": "Miss", "Master": "Master",
    "Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs",
    "Dr": "Officer", "Rev": "Officer", "Col": "Officer", "Major": "Officer", "Capt": "Officer",
    "Lady": "Noble", "Countess": "Noble", "Sir": "Noble", "Don": "Noble", "Dona": "Noble",
    "Jonkheer": "Noble",
}


def extract_title(names):
    raw = names.str.extract(r",\s*(?:the\s+)?([^.]+)\.", expand=False).str.strip()
    return raw.map(TITLE_MAP).fillna("Other")


class PassengerFeatures(BaseEstimator, TransformerMixin):
    """Turns raw titanic3 columns into model-ready columns."""

    def fit(self, X, y=None):
        X = X.copy()
        title = extract_title(X["name"])
        # age is missing for ~20% of passengers; title is a decent proxy
        # (a "Master" is a boy, a "Miss" is often young)
        self.age_by_title_ = X["age"].groupby(title).median().to_dict()
        self.age_median_ = float(X["age"].median())
        self.fare_median_ = float(X["fare"].median())
        self.embarked_mode_ = X["embarked"].mode().iloc[0]
        return self

    def transform(self, X):
        X = X.copy()
        out = pd.DataFrame(index=X.index)
        title = extract_title(X["name"])

        out["pclass"] = X["pclass"].astype(int)
        out["sex_female"] = (X["sex"] == "female").astype(int)
        out["title"] = title
        out["age_missing"] = X["age"].isna().astype(int)
        age_fill = title.map(self.age_by_title_).fillna(self.age_median_)
        out["age"] = X["age"].fillna(age_fill)
        out["is_child"] = (out["age"] < 14).astype(int)

        out["family_size"] = X["sibsp"] + X["parch"] + 1
        out["is_alone"] = (out["family_size"] == 1).astype(int)
        out["ticket_size"] = X["ticket_size"]

        # fare in the data is per ticket, not per person
        fare = X["fare"].fillna(self.fare_median_)
        out["log_fare_pp"] = np.log1p(fare / X["ticket_size"].clip(lower=1))

        out["deck"] = X["cabin"].fillna("U").str[0].replace({"T": "U"})
        out["has_cabin"] = X["cabin"].notna().astype(int)
        out["embarked"] = X["embarked"].fillna(self.embarked_mode_)
        return out


class GroupSurvival(BaseEstimator, TransformerMixin):
    """Survival rate of the *other* passengers on the same ticket.

    This is the feature behind most of the high-scoring Kaggle notebooks:
    families and travel groups tended to live or die together. It only works
    if the rate is built from training labels, and a passenger never sees
    their own label. In `fit` I store per-ticket label sums; in `transform`
    each row gets the rate of its ticket mates, minus itself if it was part
    of the fit data.
    """

    def __init__(self, prior=None):
        self.prior = prior

    def _key(self, X):
        return X["name"].astype(str) + "|" + X["ticket"].astype(str)

    def fit(self, X, y):
        y = np.asarray(y)
        tick = X["ticket"].astype(str).to_numpy()
        df = pd.DataFrame({"ticket": tick, "y": y})
        agg = df.groupby("ticket")["y"].agg(["sum", "count"])
        self.sum_ = agg["sum"].to_dict()
        self.count_ = agg["count"].to_dict()
        self.own_label_ = dict(zip(self._key(X), y))
        self.prior_ = float(y.mean()) if self.prior is None else self.prior
        return self

    def transform(self, X):
        tick = X["ticket"].astype(str)
        keys = self._key(X)
        s = tick.map(self.sum_).fillna(0).to_numpy(dtype=float, copy=True)
        c = tick.map(self.count_).fillna(0).to_numpy(dtype=float, copy=True)
        own = keys.map(self.own_label_)
        seen = own.notna().to_numpy()
        s[seen] -= own[seen].to_numpy(dtype=float)
        c[seen] -= 1

        rate = np.where(c > 0, s / np.maximum(c, 1), self.prior_)
        return pd.DataFrame(
            {"grp_known": c, "grp_surv": rate, "grp_has_info": (c > 0).astype(int)},
            index=X.index,
        )


class FeatureUnionDF(BaseEstimator, TransformerMixin):
    """Concatenate PassengerFeatures with optional GroupSurvival, keeping a DataFrame."""

    def __init__(self, group=False):
        self.group = group

    def fit(self, X, y=None):
        self.base_ = PassengerFeatures().fit(X)
        if self.group:
            self.grp_ = GroupSurvival().fit(X, y)
        return self

    def transform(self, X):
        parts = [self.base_.transform(X)]
        if self.group:
            parts.append(self.grp_.transform(X))
        # the "precomputed" leak experiment passes ready-made columns through
        extra = [c for c in X.columns if c.startswith("leak_")]
        if extra:
            parts.append(X[extra])
        return pd.concat(parts, axis=1)


CATEGORICAL = ["title", "deck", "embarked"]


def column_encoder(scale=True):
    num = StandardScaler() if scale else "passthrough"
    return ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL)],
        remainder=num,
        verbose_feature_names_out=False,
    )

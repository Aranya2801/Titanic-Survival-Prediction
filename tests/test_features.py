import numpy as np
import pandas as pd
import pytest

from titanic.data import kaggle_split, load_titanic3, xy
from titanic.evaluation import corrected_ttest
from titanic.features import GroupSurvival, PassengerFeatures, extract_title
from titanic.models import make_model


@pytest.fixture(scope="module")
def data():
    return load_titanic3()


def toy():
    return pd.DataFrame({
        "name": ["a", "b", "c", "d", "e"],
        "ticket": ["T1", "T1", "T1", "T2", "T3"],
    })


def test_dataset_shape_and_no_leaky_columns(data):
    assert data.shape[0] == 1309
    assert {"boat", "body"}.isdisjoint(data.columns)
    assert data["survived"].sum() == 500


def test_kaggle_split_matches_competition(data):
    assert kaggle_split(data).sum() == 891


def test_group_survival_never_sees_own_label():
    X = toy()
    y = np.array([1, 0, 0, 1, 0])
    out = GroupSurvival().fit(X, y).transform(X)
    # a's ticket mates are b and c -> both died
    assert out.loc[0, "grp_surv"] == 0.0
    # b's ticket mates are a (lived) and c (died)
    assert out.loc[1, "grp_surv"] == 0.5
    assert out.loc[0, "grp_known"] == 2
    # d travels alone: no information, falls back to the prior
    assert out.loc[3, "grp_has_info"] == 0
    assert out.loc[3, "grp_surv"] == pytest.approx(y.mean())


def test_group_survival_flipping_own_label_changes_nothing_for_self():
    X = toy()
    y1 = np.array([1, 0, 0, 1, 0])
    y2 = np.array([0, 0, 0, 1, 0])
    a = GroupSurvival(prior=0.4).fit(X, y1).transform(X)
    b = GroupSurvival(prior=0.4).fit(X, y2).transform(X)
    assert a.loc[0, "grp_surv"] == b.loc[0, "grp_surv"]


def test_group_survival_for_unseen_passenger_uses_all_train_mates():
    gs = GroupSurvival().fit(toy(), np.array([1, 0, 0, 1, 0]))
    new = pd.DataFrame({"name": ["z"], "ticket": ["T1"]})
    out = gs.transform(new)
    assert out.loc[0, "grp_known"] == 3
    assert out.loc[0, "grp_surv"] == pytest.approx(1 / 3)


def test_titles():
    names = pd.Series(["Smith, Mr. John", "Doe, Mlle. Ann", "Rothes, the Countess. of (Lucy)",
                       "X, Master. Tom"])
    assert extract_title(names).tolist() == ["Mr", "Miss", "Noble", "Master"]


def test_age_imputation_learned_from_fit_data_only(data):
    X, _ = xy(data)
    a = PassengerFeatures().fit(X.iloc[:600])
    b = PassengerFeatures().fit(X.iloc[600:])
    assert a.age_by_title_ != b.age_by_title_
    out = a.transform(X)
    assert out["age"].notna().all()


def test_pipeline_fits_and_predicts(data):
    X, y = xy(data)
    m = make_model("logreg", group=True).fit(X.iloc[:1000], y[:1000])
    p = m.predict_proba(X.iloc[1000:])[:, 1]
    assert p.shape == (309,)
    assert ((p >= 0) & (p <= 1)).all()


def test_corrected_ttest_is_more_conservative_than_naive():
    rng = np.random.default_rng(0)
    a = 0.82 + rng.normal(0, 0.03, 50)
    b = a - 0.01 + rng.normal(0, 0.01, 50)
    _, t, p = corrected_ttest(a, b)
    d = a - b
    naive_t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    assert abs(t) < abs(naive_t)
    assert 0 <= p <= 1

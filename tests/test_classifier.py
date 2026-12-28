import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.utils.estimator_checks import parametrize_with_checks

from evida import EVIDA, Indicators
from evida._classifier import POINTS, round_to_sum
from evida._model import EVIDA as Core


@parametrize_with_checks([EVIDA()])
def test_scikit_learn(estimator, check):
    check(estimator)


def table(n=400, p=5, K=2, seed=0):
    r = np.random.default_rng(seed)
    y = r.integers(0, K, n)
    return r.normal(size=(n, p)) + y[:, None] * np.linspace(0.2, 1, p), y


def mixed(n=600, seed=3):
    """Numbers, names and gaps; the class shares depend on both."""
    r = np.random.default_rng(seed)
    X, y = table(n, 3, 2, seed)
    X = pd.DataFrame(X, columns=["age", "dose", "level"])
    X["organ"] = np.where(r.random(n) < 0.5, np.array(["liver", "lung"])[y], r.choice(["liver", "lung", "bone"], n))
    X["sex"] = pd.Categorical(r.choice(["f", "m"], n))
    return X.mask(r.random(X.shape) < 0.15), np.where(y == 1, "ill", "healthy")


@pytest.mark.parametrize("K", [2, 3, 7])
def test_probabilities(K):
    X, y = table(K=K)
    P = EVIDA().fit(X, y).predict_proba(X)
    assert P.shape == (len(X), K) and np.allclose(P.sum(1), 1) and (P > 0).all()


def test_nothing_known_gives_the_class_shares():
    X, y = table()
    m = EVIDA().fit(np.where(np.random.default_rng(1).random(X.shape) < 0.3, np.nan, X), y)
    assert np.allclose(m.predict_proba(np.full((1, 5), np.nan))[0], np.bincount(y) / len(y), atol=1e-6)


def test_same_data_same_model():
    X, y = mixed()
    a, b = EVIDA().fit(X, y), EVIDA().fit(X, y)
    assert np.array_equal(a.predict_proba(X), b.predict_proba(X))
    assert np.array_equal(pickle.loads(pickle.dumps(a)).predict_proba(X), a.predict_proba(X))


def test_wrapper_does_not_change_the_core():
    X, y = table(K=3)
    X[::7, 2] = np.nan
    assert np.array_equal(EVIDA().fit(X, y).predict_proba(X), Core().fit(X, y, 3).predict_proba(X))


@pytest.mark.parametrize("K", [2, 3])
def test_explanation_adds_up(K):
    X, y = mixed()
    if K == 3:
        y = np.where(np.random.default_rng(5).random(len(y)) < 0.2, "unclear", y)
    m = EVIDA().fit(X, y)
    P = m.predict_proba(X)
    for i in range(25):
        for target in m.classes_:
            e, k = m.explain(X.iloc[i], target), list(m.classes_).index(target)
            assert e.probability == pytest.approx(P[i, k], abs=1e-6)
            total = e.effects.effect_alone.sum() + e.effects.joint_correction.sum() + e.pairs.points.sum()
            assert e.total_points == pytest.approx(total, abs=1e-6)
            q = np.exp((e.class_points - e.class_points.max()) / POINTS)
            assert (q / q.sum())[target] == pytest.approx(P[i, k], abs=1e-6)
            if K == 2:
                odds = e.base_probability / (1 - e.base_probability) * 2 ** (e.total_points / 10)
                assert odds / (1 + odds) == pytest.approx(P[i, k], abs=1e-6)
                odds = e.base_probability / (1 - e.base_probability) * 2 ** (e.effects.effect_alone / 10)
                assert np.allclose(odds / (1 + odds), e.effects.probability_alone, atol=1e-6)


def test_effect_alone_is_the_prediction_with_one_known_feature():
    X, y = mixed()
    m = EVIDA().fit(X, y)
    row = X.iloc[[4]]
    for r in m.explain(row).effects.itertuples():
        only = row.copy()
        only.loc[:, only.columns != r.feature] = np.nan
        assert m.predict_proba(only)[0, 1] == pytest.approx(r.probability_alone, abs=1e-6)


def test_text():
    X, y = mixed()
    m = EVIDA().fit(X, y)
    assert "TOTAL" in m.report(X.iloc[0]) and "TOPLAM" in m.report(X.iloc[0], lang="tr")
    a = np.array([3.4, -2.6, 1.3, 0.4])
    assert round_to_sum(a).sum() == round(a.sum()) and np.abs(round_to_sum(a) - a).max() < 1


def test_tables():
    X, y = mixed()
    m = EVIDA().fit(X, y)
    t = m.evidence_table("age", "ill")
    assert t.n_train.sum() == X.age.notna().sum()
    value = X.age.dropna().iloc[0]
    cell = t[(t.lower <= value) & (value < t.upper)].effect_alone.item()
    only = pd.DataFrame([[value] + [np.nan] * 4], columns=X.columns)
    assert m.explain(only, "ill").effects.effect_alone.item() == pytest.approx(cell, abs=1e-4)
    M = m.overlap()
    assert (np.diag(M) == 1).all() and (M.to_numpy() >= 0).all()


def test_indicators():
    X = pd.DataFrame(dict(a=[1.0, np.nan] * 20, b=["x", None, "y", "x"] * 10, c=(["p"] * 19 + ["q"] * 15 + ["r"] * 6)))
    e = Indicators().fit(X)
    assert e.names_ == ["a", "b=y", "c=p", "c=q"] and [len(g) for g in e.groups_] == [1, 1, 2]
    Z = e.transform(pd.DataFrame(dict(a=[2.0, 3.0], b=["x", None], c=["r", "new"])))
    assert np.array_equal(Z, [[2, 0, 0, 0], [3, np.nan, 0, 0]], equal_nan=True)


def test_input_checks():
    X, y = table()
    m = EVIDA().fit(X, y)
    with pytest.raises(ValueError):
        EVIDA().fit(np.ones_like(X), y)
    with pytest.raises(ValueError):
        EVIDA().fit(X, np.zeros(len(X)))
    with pytest.raises(ValueError):
        m.explain(X[0, :3])
    with pytest.raises(ValueError):
        m.explain(X[0], target="none of these")
    with pytest.raises(ValueError):
        EVIDA().fit(np.random.default_rng(0).normal(size=(260, 2)), np.arange(260) % 65)


def test_notes():
    r = np.random.default_rng(2)
    X, y = table(n=600)
    X = np.hstack([X, X[:, [4]] + r.normal(0, 0.3, (600, 1))])
    X[r.random(600) < 0.2, 5] = np.nan
    X[(r.random(600) < 0.5) & (y == 0), 0] = np.nan  # known more often in class 1
    m, n = EVIDA().fit(X, y), int((~np.isnan(X[:, 5])).sum())
    rows = X[(~np.isnan(X[:, 5])) & (np.abs(X[:, 4]) > 1) & (~np.isnan(X[:, 0]))][:20]
    notes = pd.concat([m.explain(x).notes for x in rows])
    pair = notes[(notes.kind == "overlap") & (notes.feature_1 == "x5") & (notes.feature_2 == "x6")]
    assert len(pair) and (pair.n_train == n).all()
    assert (notes[notes.kind == "measured"].feature_1 == "x1").all() and (notes.kind == "measured").any()

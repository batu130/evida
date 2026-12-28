"""Tuning, calibration and scores shared by all rivals."""
from itertools import product

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.model_selection import StratifiedKFold

clip = lambda P: np.clip(P, 1e-6, 1)
grid = lambda **k: [dict(zip(k, v)) for v in product(*k.values())]
rows = lambda X, i: X.iloc[i].reset_index(drop=True) if isinstance(X, pd.DataFrame) else X[i]


def softmax(F):
    F = np.exp(F - F.max(-1, keepdims=True))
    return F / F.sum(-1, keepdims=True)


def log_loss(P, y):
    return float(-np.log(clip(P[np.arange(len(y)), y])).mean())


def temperature(P, y):
    """One number t that minimizes the log loss of softmax(t log P) on out-of-fold predictions."""
    L = np.log(clip(P))
    return float(np.exp(minimize_scalar(lambda a: log_loss(softmax(L * np.exp(a)), y), bounds=(-2.5, 2.5), method="bounded").x))


def tempered(P, t):
    return softmax(t * np.log(clip(P)))


def inner_folds(y, copies=1, n_folds=3):
    """Fold number of every row; the copies of a row share a fold. ``use`` marks the rows on which a setting is judged:
    all rows, or only the masked copies when there are any."""
    n = len(y) // copies
    fold = np.zeros(n, int)
    for i, (_, b) in enumerate(StratifiedKFold(n_folds, shuffle=True, random_state=7).split(np.zeros(n), y[:n])):
        fold[b] = i
    return np.tile(fold, copies), np.arange(len(y)) >= (n if copies > 1 else 0)


def held_out(y, copies, seed, share=0.15):
    """Rows for early stopping: a stratified share of the rows, with all their copies."""
    n, r = len(y) // copies, np.random.default_rng(seed)
    out = np.zeros(n, bool)
    for c in np.unique(y[:n]):
        i = np.flatnonzero(y[:n] == c)
        out[r.permutation(i)[: max(1, int(round(share * len(i)))) if len(i) > 1 else 0]] = True
    return np.tile(out, copies)


def all_classes(model, P, K):
    """Probabilities with one column per class, also when a class is absent from a training part."""
    P, c = np.asarray(P, float), np.asarray(getattr(model, "classes_", np.arange(K))).astype(int)
    if P.shape[1] == K:
        return P
    out = np.zeros((len(P), K))
    out[:, c] = P
    return out


def tune(make, settings, X, y, K, copies, test, final=None):
    """Grid search in three inner folds for log loss, one temperature from the out-of-fold predictions of the chosen setting,
    refit on all rows, predictions for the tables in ``test``. ``final`` holds settings of the final model only (more starts
    of a network); the out-of-fold predictions are then made once more with them."""
    fold, use = inner_folds(y, copies)

    def out_of_fold(a):
        O = np.zeros((len(y), K))
        for i in range(3):
            m = make(K, copies, **a).fit(rows(X, fold != i), y[fold != i])
            O[fold == i] = all_classes(m, m.predict_proba(rows(X, fold == i)), K)
        return O

    best = None
    for a in settings:
        O = out_of_fold(a)
        v = log_loss(O[use], y[use])
        if best is None or v < best[0] - 1e-12:
            best = v, a, O
    _, a, O = best
    if final:
        a = dict(a, **final)
        O = out_of_fold(a)
    t = temperature(O[use], y[use])
    m = make(K, copies, **a).fit(X, y)
    return {k: tempered(all_classes(m, m.predict_proba(Q), K), t) for k, Q in test.items()}, dict(a, temperature=t)

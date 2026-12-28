"""The closest interpretable relatives: weighted naive Bayes (after WANBIA-CLL), FlagGAM and M-GAM.

They take a matrix of numbers with NaN for missing values. ``owner`` gives the feature to which a column belongs, so that the
0/1 columns of one nominal feature share one missingness flag.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2_contingency, norm
from sklearn.linear_model import LogisticRegression

from protocol import all_classes, inner_folds, log_loss, softmax, temperature, tempered


# ---------------------------------------------------------------- weighted naive Bayes (Zaidi et al., JMLR 2013)
class WeightedNB:
    """score_k = log pi_k + sum over the known features of w_j log P(x_j | k); the weights w_j >= 0 minimize the conditional
    log loss. In favor of the rival, the number of bins and a ridge penalty towards w = 1 are tuned."""

    def __init__(self, K, copies, bins, ridge):
        self.K, self.bins, self.ridge = K, bins, ridge

    def _terms(self, X):
        T = np.zeros((X.shape[1], len(X), self.K))
        for j, (c, t) in enumerate(zip(self.cut, self.tab)):
            o = ~np.isnan(X[:, j])
            T[j, o] = t[np.searchsorted(c, X[o, j], "right")]
        return T

    def fit(self, X, y):
        self.lp, self.cut, self.tab = np.log((np.bincount(y, minlength=self.K) + 1e-9) / len(y)), [], []
        for j in range(X.shape[1]):
            o = ~np.isnan(X[:, j])
            x = X[o, j]
            u = np.unique(x)
            c = (u[1:] + u[:-1]) / 2 if len(u) <= max(10, self.bins) else np.unique(np.quantile(x, np.linspace(0, 1, self.bins + 1)[1:-1]))
            N = np.zeros((len(c) + 1, self.K))
            np.add.at(N, (np.searchsorted(c, x, "right"), y[o]), 1)
            self.cut.append(c)
            self.tab.append(np.log((N + 1 / len(N)) / (N.sum(0) + 1)))
        T, n, Y = self._terms(X), len(y), np.eye(self.K)[y]

        def f(w):
            F = self.lp + np.tensordot(w, T, 1)
            F = F - F.max(1, keepdims=True)
            E = np.exp(F)
            Z = E.sum(1, keepdims=True)
            loss = -(F[np.arange(n), y] - np.log(Z[:, 0])).sum() + self.ridge * ((w - 1) ** 2).sum()
            return loss, np.tensordot(T, E / Z - Y, ([1, 2], [0, 1])) + 2 * self.ridge * (w - 1)

        p = X.shape[1]
        self.w = minimize(f, np.ones(p), jac=True, method="L-BFGS-B", bounds=[(0, None)] * p, options=dict(maxiter=300)).x
        return self

    def predict_proba(self, X):
        return softmax(self.lp + np.tensordot(self.w, self._terms(X), 1))


# ---------------------------------------------------------------- FlagGAM (Zhao et al., arXiv 2605.31189), our implementation
def _cuts(x, y, K):
    """Flags of one column: equality for at most 10 values, otherwise the best low and the best high quantile threshold;
    support of at least max(20, 2%), capped at 200, and Benjamini-Hochberg q <= 0.05."""
    o = ~np.isnan(x)
    v, t = x[o], y[o]
    n, support, u = len(v), min(200, max(20, int(np.ceil(0.02 * len(x))))), np.unique(v)
    if len(u) < 2:
        return []
    if len(u) <= 10:
        C = [("=", c) for c in u]
    else:
        C = [("<", c) for c in np.unique(np.quantile(v, np.arange(0.05, 0.46, 0.05)))]
        C += [(">", c) for c in np.unique(np.quantile(v, np.arange(0.55, 0.96, 0.05)))]
    R = []
    for s, c in C:
        f = v == c if s == "=" else v <= c if s == "<" else v >= c
        a = f.sum()
        if a < support or n - a < support:
            continue
        if K == 2:
            p1, p0, pp = t[f].mean(), t[~f].mean(), t.mean()
            se, e = np.sqrt(pp * (1 - pp) * (1 / a + 1 / (n - a))), abs(p1 - p0)
            pv = 2 * norm.sf(e / se) if se > 0 else 1
        else:
            T = np.array([np.bincount(t[f], minlength=K), np.bincount(t[~f], minlength=K)])
            c2, pv, _, _ = chi2_contingency(T[:, T.sum(0) > 0])
            e = np.sqrt(c2 / n)
        R.append((s, c, pv, e))
    if not R:
        return []
    pv = np.array([r[2] for r in R])
    order, q = np.argsort(pv), np.empty(len(pv))
    q[order] = np.minimum.accumulate((pv[order] * len(pv) / np.arange(1, len(pv) + 1))[::-1])[::-1]
    R = [r for r, w in zip(R, q) if w <= 0.05]
    if len(u) <= 10:
        return [(s, c) for s, c, _, _ in R]
    return [max((r for r in R if r[0] == s), key=lambda r: r[3])[:2] for s in "<>" if any(r[0] == s for r in R)]


def _find_flags(X, y, K, first):
    F = [(j, s, c) for j in range(X.shape[1]) for s, c in _cuts(X[:, j], y, K)]
    for j in first:  # one missingness flag per feature, if missing itself carries information
        e = np.isnan(X[:, j])
        if e.any() and _cuts(e.astype(float), y, K):
            F.append((j, "?", 0))
    return F


def _flags(X, F):
    with np.errstate(invalid="ignore"):
        S = [X[:, j] == c if s == "=" else X[:, j] <= c if s == "<" else X[:, j] >= c if s == ">" else np.isnan(X[:, j]) for j, s, c in F]
    return np.array(S, float).T if S else np.zeros((len(X), 1))


def flaggam(X, y, K, copies, test, owner):
    """Flags are selected again in every inner fold; the penalty of the final logistic regression is tuned."""
    first, settings, O = np.unique(owner, return_index=True)[1], (0.01, 0.1, 1, 10), np.zeros((4, len(y), K))
    fold, use = inner_folds(y, copies)
    make = lambda c, A, t: LogisticRegression(C=c, max_iter=2000).fit(A, t)
    for i in range(3):
        F = _find_flags(X[fold != i], y[fold != i], K, first)
        A, B = _flags(X[fold != i], F), _flags(X[fold == i], F)
        for s, c in enumerate(settings):
            m = make(c, A, y[fold != i])
            O[s, fold == i] = all_classes(m, m.predict_proba(B), K)
    s = int(np.argmin([log_loss(O[q][use], y[use]) for q in range(4)]))
    t, F = temperature(O[s][use], y[use]), _find_flags(X, y, K, first)
    m = make(settings[s], _flags(X, F), y)
    return {k: tempered(all_classes(m, m.predict_proba(_flags(Q, F)), K), t) for k, Q in test.items()}, dict(C=settings[s], temperature=t, flags=len(F))


# ---------------------------------------------------------------- M-GAM (McTavish et al., NeurIPS 2024): two classes
LAMBDA = [20, 10, 5, 2, 1, 0.5, 0.4, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005]


def _binarize(X, tests, owner):
    """Rule of the authors: quantile thresholds, missingness flags, and products of flags with thresholds of other features."""
    p, first = X.shape[1], np.unique(owner, return_index=True)[1]
    gaps = [j for j in first if np.isnan(X[:, j]).any()]
    cut = []
    for j in range(p):
        v = X[~np.isnan(X[:, j]), j]
        for c in np.unique(np.quantile(v, np.linspace(0, 1, 10)[1:-1])) if len(v) else []:
            if (v <= c).any() and (v > c).any():
                cut.append((j, c))
    size = (len(gaps) + len(cut) * (1 + len(gaps))) * (len(X) + sum(map(len, tests))) * 8
    if size > 9e9:
        raise MemoryError(f"the 0/1 design of M-GAM would need {size / 1e9:.0f} GB")

    def design(Q, products):
        with np.errstate(invalid="ignore"):
            T = np.array([Q[:, j] <= c for j, c in cut]).T
        N = np.array([np.isnan(Q[:, j]) for j in gaps]).T.reshape(len(Q), len(gaps))
        return np.hstack([N, T] + [N[:, [a]] & T[:, b] for a, b in products]).astype(float)

    with np.errstate(invalid="ignore"):
        T = np.array([X[:, j] <= c for j, c in cut]).T
    products = []
    for a, g in enumerate(gaps):
        b = [i for i, (j, _) in enumerate(cut) if owner[j] != owner[g] and (np.isnan(X[:, g]) & T[:, i]).any()]
        if b:
            products.append((a, b))
    return design(X, products), [design(Q, products) for Q in tests]


def mgam(X, y, K, copies, test, owner):
    import fastsparsegams as fs

    if K != 2:
        raise ValueError("M-GAM handles two classes")
    fit = lambda A, t, lam: fs.fit(A, (t * 2 - 1).astype(int), loss="Exponential", max_support_size=100, algorithm="CDPSI", lambda_grid=[list(lam)], num_lambda=None, num_gamma=None)

    def path(m, B):
        F = B @ np.asarray(m.coeffs[0].todense()) + np.asarray(m.intercepts[0]).ravel()
        return 1 / (1 + np.exp(-2 * np.clip(F, -30, 30)))

    both, lam = lambda p: np.c_[1 - p, p], [copies * v for v in LAMBDA]
    fold, use = inner_folds(y, copies)
    O = np.full((len(y), len(lam)), np.nan)
    for i in range(3):
        A, (B,) = _binarize(X[fold != i], [X[fold == i]], owner)
        p = path(fit(A, y[fold != i], lam), B)
        O[fold == i, : p.shape[1]] = p
    loss = [log_loss(both(O[use, g]), y[use]) if np.isfinite(O[use, g]).all() else np.inf for g in range(len(lam))]
    g = int(np.argmin(loss))
    t = temperature(both(O[use, g]), y[use])
    A, B = _binarize(X, list(test.values()), owner)
    m = fit(A, y, lam[: g + 1])
    return {k: tempered(both(path(m, b)[:, -1]), t) for k, b in zip(test, B)}, dict(penalty=lam[g], temperature=t)

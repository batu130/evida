"""Numerical checks of the statements proved in the paper, for the core rule (u = 1, d = 0, exact evidence)."""
import numpy as np
import pytest

from evida._model import EVIDA as Core


def gaussian_case(r, s, equal=False):
    """Effects delta > 0 and a within-class correlation matrix rho >= 0 of s features (signs aligned)."""
    if equal:
        rho = np.full((s, s), r.uniform(0, 0.95))
        np.fill_diagonal(rho, 1)
        return np.full(s, r.uniform(0.2, 2)), rho
    L = np.abs(r.normal(size=(s, 2))) * (r.random((s, 2)) < 0.6)
    C = L @ L.T + np.diag(r.uniform(0.3, 2, s))
    d = np.sqrt(np.diag(C))
    return r.uniform(0.2, 2, s), C / d[:, None] / d[None]


def rule(delta, rho):
    """K: slopes of the evidence, n: denominators, a: weights of the Bayes rule, b: weights of the core rule."""
    K = rho * delta[None] / delta[:, None]  # K[j, i] = slope M_ij of the evidence of i on that of j
    n = K.sum(1)
    return K, n, np.linalg.solve(K, np.ones(len(n))), 1 / n


@pytest.mark.parametrize("seed", range(200))
def test_theorem(seed):
    r = np.random.default_rng(seed)
    delta, rho = gaussian_case(r, int(r.integers(1, 9)))
    K, n, a, b = rule(delta, rho)
    z = r.normal(size=(5, len(n)))
    assert np.allclose((delta * z * a).sum(1), z @ np.linalg.solve(rho, delta))  # shares a give the Bayes rule
    P = K / n[:, None]
    I = np.eye(len(n))
    Pi = np.linalg.inv(P)
    assert np.allclose(a - b, Pi @ (I - P) @ b)  # exact error
    linked = (rho > 0) & ~np.eye(len(n), dtype=bool)
    gap = np.abs(b[:, None] - b[None])[linked].max() if linked.any() else 0.0
    assert np.abs(a - b).max() <= np.abs(Pi).sum(1).max() * (1 - 1 / n.max()) * gap + 1e-9  # bound
    ev = np.linalg.eigvals(I - P)
    assert np.abs(ev.imag).max() < 1e-7 and ev.real.min() > -1e-9 and ev.real.max() < 1
    c, t = b.copy(), b.copy()
    for _ in range(20000):
        t = (I - P) @ t
        c += t
        if np.abs(t).max() < 1e-13:
            break
    assert np.allclose(c, a, atol=1e-6)  # the series that starts with the core rule converges to the Bayes rule


@pytest.mark.parametrize("seed", range(50))
def test_exact_iff_denominators_agree_within_components(seed):
    r = np.random.default_rng(seed)
    blocks = [gaussian_case(r, int(r.integers(1, 5)), equal=True) for _ in range(int(r.integers(1, 4)))]
    s = sum(len(d) for d, _ in blocks)
    delta, rho, o = np.concatenate([d for d, _ in blocks]), np.zeros((s, s)), 0
    for d, c in blocks:
        rho[o : o + len(d), o : o + len(d)] = c
        o += len(d)
    _, _, a, b = rule(delta, rho)
    assert np.allclose(a, b)  # n is constant on every component
    delta, rho = gaussian_case(r, 4)
    rho = 0.5 * rho + 0.5 * np.full((4, 4), 0.4) + np.diag(1 - 0.5 - 0.2 * np.ones(4))
    np.fill_diagonal(rho, 1)
    _, n, a, b = rule(delta, rho)
    assert np.ptp(n) < 1e-9 or np.abs(a - b).max() > 1e-9  # one component, unequal n: not exact


def test_shares_of_the_core_rule_keep_the_direction_of_the_evidence():
    delta, rho = np.array([0.5, 1.5]), np.array([[1, 0.8], [0.8, 1]])
    K, n, a, b = rule(delta, rho)
    first = b + (np.eye(2) - K / n[:, None]) @ b
    assert np.allclose(a, [-3.888889, 2.037037]) and np.allclose(b, [0.294118, 0.789474], atol=1e-6)
    assert a[0] < 0 and first[0] < 0 and (b > 0).all() and (b <= 1).all()


@pytest.mark.parametrize("seed", range(30))
def test_excess_log_loss_is_bounded(seed):
    r = np.random.default_rng(seed)
    s = int(r.integers(1, 6))
    delta, rho = gaussian_case(r, s)
    _, _, a, b = rule(delta, rho)
    H = delta[:, None] * (rho + np.outer(delta, delta) / 4) * delta[None]
    y = r.random(20000) < 0.5
    E = delta * (r.multivariate_normal(np.zeros(s), rho, len(y)) + np.where(y, 0.5, -0.5)[:, None] * delta)
    f, g = E @ a, E @ b
    p = 1 / (1 + np.exp(-f))
    excess = p * (np.logaddexp(0, -g) - np.logaddexp(0, -f)) + (1 - p) * (np.logaddexp(0, g) - np.logaddexp(0, f))
    assert excess.mean() <= (a - b) @ H @ (a - b) / 8 * 1.1 + 1e-9


def test_repeats_of_any_distribution():
    """Two groups that are independent within the classes, one feature given three times: exact for every set S."""
    r = np.random.default_rng(0)
    p = r.dirichlet(np.ones(4), size=(2, 2))  # group x class x value
    E = np.log(p[:, 1] / p[:, 0])
    group = np.array([0, 0, 0, 1])
    for known in range(1, 16):
        S = np.flatnonzero([(known >> j) & 1 for j in range(4)])
        n = np.array([(group[S] == group[j]).sum() for j in S])
        for v in np.ndindex(4, 4):
            rule_ = sum(E[group[j], v[group[j]]] / m for j, m in zip(S, n))
            assert np.isclose(rule_, sum(E[g, v[g]] for g in np.unique(group[S])))


def test_copies_are_treated_alike():
    r = np.random.default_rng(0)
    y = r.integers(0, 2, 400)
    X = r.normal(size=(400, 5)) + y[:, None] * np.linspace(0.2, 1, 5)
    m = Core(aug=0, pairs=False).fit(np.hstack([X, X[:, [4]], X[:, [4]]]), y, 2)
    assert np.allclose(m.u[[4, 5, 6]], m.u[4], atol=1e-6)


def test_denominators_grow_with_the_known_features():
    r = np.random.default_rng(1)
    y = r.integers(0, 2, 300)
    X = r.normal(size=(300, 6)) + r.normal(size=(300, 1)) + y[:, None]
    M = Core().fit(X, y, 2).M
    n = np.array([[M[:s, j].sum() for j in range(2)] for s in range(2, 7)])
    assert (n >= 1).all() and (np.diff(n, axis=0) >= 0).all()

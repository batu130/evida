"""The kernels of ``_core.c`` in NumPy, used when no compiled extension is available.

The results agree with the compiled kernels up to rounding (``tests/test_backends.py``); training is slower.
"""

import numpy as np


def _soft(F):
    F = np.exp(F - F.max(1, keepdims=True))
    return F / F.sum(1, keepdims=True)


class _L:
    @staticmethod
    def lg(n, J, K, idx, w, wd, y, sw, lp, u, E, d, nc, gu, gd, P):
        """Score F = lp + sum_j [w_ij u_j E(c, y) + wd_ij d(c)]; weighted log loss, gradient and probabilities on request."""
        i = np.arange(n) if P is not None else np.flatnonzero(sw[:n])
        ix, a, b, yi = idx[i], w[i].astype(float), wd[i].astype(float), y[i].astype(int)
        b = np.where(a == 0, 0.0, b)
        e = E[ix, yi[:, None]].astype(float) if E is not None else None
        F = lp + np.einsum('ij,ijk->ik', b, d[ix])
        if e is not None:
            F = F + np.einsum('ij,ijk->ik', a * u, e)
        F = _soft(F)
        r_ = np.arange(len(i))
        s = sw[i]
        if P is not None:
            P[:] = F
        L = -(s * np.log(np.maximum(F[r_, yi], 1e-12))).sum()
        if gd is not None:
            r = F.copy()
            r[r_, yi] -= 1
            r *= s[:, None]
            gd[:] = 0
            for k in range(K):
                gd[:, k] = np.bincount(ix.ravel(), (b * r[:, [k]]).ravel(), nc)
            if gu is not None:
                gu[:] = (a * np.einsum('ijk,ik->ij', e, r)).sum(0) if e is not None else 0
        return float(L)

    @staticmethod
    def lg2(n, J, idx, ev, wd, y, sw, c0, u, d, nc, gu, gd, t):
        """Two classes, fast form: f = c0 + sum_j [ev_ij u_j + wd_ij (d1 - d0)]."""
        i = np.flatnonzero(sw[:n])
        ix, e, b = idx[i], ev[i].astype(float), wd[i].astype(float)
        t_ = d[:, 1] - d[:, 0]
        with np.errstate(over='ignore'):
            p = 1 / (1 + np.exp(-(c0 + e @ u + (b * t_[ix]).sum(1))))
        yi = y[i].astype(float)
        q = np.where(yi > 0, p, 1 - p)
        r = sw[i] * (p - yi)
        gu[:] = r @ e
        g = np.bincount(ix.ravel(), (b * r[:, None]).ravel(), nc)
        gd[:, 1] = g
        gd[:, 0] = -g
        return float(-(sw[i] * np.log(np.maximum(q, 1e-12))).sum())

    @staticmethod
    def pr(n, J, K, idx, w, wd, lp, u, Ef, d, P):
        F = (
            lp
            + np.einsum('ij,ijk->ik', w.astype(float) * u, Ef[idx])
            + np.einsum('ij,ijk->ik', np.where(w == 0, 0.0, wd.astype(float)), d[idx])
        )
        P[:] = _soft(F)

    @staticmethod
    def pen(nc, K, lam, d, ne, ea, eb, we, g):
        """0.5 lam |d|^2 + 0.5 sum_edges we (d_a - d_b)^2 and its gradient."""
        v = d[ea] - d[eb]
        q = we[:, None] * v
        g += lam[:, None] * d
        for k in range(K):
            g[:, k] += np.bincount(ea, q[:, k], nc) - np.bincount(eb, q[:, k], nc)
        return float(0.5 * (lam[:, None] * d * d).sum() + 0.5 * (q * v).sum())

    @staticmethod
    def scan(n, p, G, K, nf, b, R, H, fo, m, I, J, lam, out):
        """Cross-fitted gain of the candidate pairs."""
        C = G * G
        fo = fo.astype(int)
        for q in range(m):
            x, z = b[:, I[q]].astype(int), b[:, J[q]].astype(int)
            o = (x >= 0) & (z >= 0)
            h = fo[o] * C + x[o] * G + z[o]
            g = 0.0
            for k in range(K):
                A = np.bincount(h, R[o, k].astype(float), nf * C).reshape(nf, C)
                B = np.bincount(h, H[o, k].astype(float), nf * C).reshape(nf, C)
                dl = (A.sum(0) - A) / (B.sum(0) - B + lam)
                g += np.where(B == 0, 0.0, A * dl - 0.5 * B * dl * dl).sum()
            out[q] = g

    @staticmethod
    def _evidence(A, B, N, m, full, loo, fill):
        K = A.shape[1]
        S = B.sum(1, keepdims=True)
        some = S[:, 0] > 0
        q = B / np.where(S > 0, S, 1)
        with np.errstate(all='ignore'):
            v = np.log((A + m * q) / (B + m * q))
            v = np.where(some[:, None], v - v.mean(1, keepdims=True), 0.0)
            for y in range(K):
                e = np.zeros(K)
                e[y] = 1
                l = np.log((np.maximum(A - e, 0) + m * q) / (np.maximum(B - q, 0) + m * q))
                l -= l.mean(1, keepdims=True)
                occupied = some & (N[:, y] > 0)
                loo[:, y] = np.where(occupied[:, None], l, v if fill else loo[:, y])
        if full is not None:
            full[:] = v

    @staticmethod
    def pairev(gi, gj, K, zi, zj, rho, h, N, X, m, full, loo):
        """Two-way evidence: observed over expected counts, smoothed with a two-dimensional kernel."""
        c0 = 1 / (2 * h * h * (1 - rho * rho))
        a, b = np.repeat(zi, gj), np.tile(zj, gi)
        da, db = a[:, None] - a[None], b[:, None] - b[None]
        w = (da * da + db * db - 2 * rho * da * db) * c0
        W = np.where((da * da * 0.5 / (h * h) <= 12) & (w <= 12) & (X.sum(1) != 0)[None], np.exp(-w), 0.0)
        _L._evidence(W @ N, W @ X, N, m, full, loo, True)

    @staticmethod
    def pairgain(no, K, zi, zj, rho, h, N, X, m, loo):
        da, db = zi[:, None] - zi[None], zj[:, None] - zj[None]
        w = (da * da + db * db - 2 * rho * da * db) / (2 * h * h * (1 - rho * rho))
        W = np.where(w <= 12, np.exp(-w), 0.0)
        _L._evidence(W @ N, W @ X, N, m, None, loo, False)

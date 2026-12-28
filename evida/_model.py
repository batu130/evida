"""The frozen EVIDA algorithm.

The statements below are those of ``benchmarks/frozen/evida.py`` (SHA-256 030201de...), the file with which every
experiment of the paper was run. Only the layout, the comments and the loading of the numerical kernels differ;
``tests/test_frozen.py`` checks this on the syntax tree.

Symbols of the paper and names in the code
------------------------------------------
====================  =====================================================================================
paper                 code
====================  =====================================================================================
``E_jk(b)``           ``Ef`` (full table), ``El`` (own label left out), rows ``off[j]:off[j + 1]``
``h_j``, ``u_j^0``    ``h[j]``, ``s0[j]``
``M``, ``n_j(S)``     ``M`` (``M2`` with two-way tables), ``N`` in :meth:`wt`
``u_j``, ``d_jk(b)``  ``u[j]``, ``d`` (same rows as ``Ef``)
``(lambda, rho)``     one entry of ``LAM``
``pi_k``              ``pi`` (``lp`` is its logarithm)
====================  =====================================================================================
"""

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.model_selection import StratifiedKFold

from ._backend import _L, _d, _p


def soft(F):
    F = F - F.max(1, keepdims=True)
    F = np.exp(F)
    return F / F.sum(1, keepdims=True)


def lbfgs(f, x, mit=300, m=8, ftol=1e-7, gtol=1e-6):
    """Short L-BFGS for a convex objective."""
    S = np.zeros((m, len(x)))
    Y = np.zeros((m, len(x)))
    R = np.zeros(m)
    k = 0
    F, g = f(x)
    hs = [F]
    H = 1.0
    nk = 0
    t = 1.0 / max(np.abs(g).sum() * 1e-0, 1.0)
    for it in range(mit):
        if np.abs(g).max() < gtol:
            break
        q = g.copy()
        al = {}
        ids = [(k - 1 - i) % m for i in range(nk)]
        for i in ids:
            al[i] = R[i] * (S[i] @ q)
            q -= al[i] * Y[i]
        q *= H
        for i in reversed(ids):
            q += (al[i] - R[i] * (Y[i] @ q)) * S[i]
        gq = g @ q
        if gq <= 0:
            q = g.copy()
            gq = g @ g
            nk = 0
        t = 1.0 if nk else min(1.0, 1.0 / np.sqrt(gq))
        for _ in range(20):
            xn = x - t * q
            Fn, gn = f(xn)
            if Fn <= F - 1e-4 * t * gq:
                break
            t *= 0.4
        else:
            break
        s_ = xn - x
        y_ = gn - g
        sy = s_ @ y_
        if sy > 1e-14:
            S[k % m] = s_
            Y[k % m] = y_
            R[k % m] = 1 / sy
            H = sy / (y_ @ y_)
            k = (k + 1) % m if nk == m else k + 1
            nk = min(nk + 1, m)
            k %= m
        x, F, g = xn, Fn, gn
        hs.append(F)
        if it >= 6 and hs[-6] - F <= 5 * ftol * max(abs(F), 1e-3):
            break
    return x, it + 1


class EVIDA:
    """Shared evidence tables plus a convex correction learned from the remaining error.

    This is the frozen algorithm. Use :class:`evida.EVIDA`, which checks the input and explains predictions.
    """

    def __init__(
        s,
        B=64,
        G=12,
        m=2.0,
        H1=(0.05, 0.1, 0.2, 0.35, 0.6),
        maxpair=20,
        LAM=(
            (1e5, 10.0),
            (1e4, 1.0),
            (1000.0, 0.1),
            (100.0, 0.03),
            (30.0, 0.01),
            (10.0, 0.01),
            (3.0, 0.01),
            (1.0, 0.01),
            (0.3, 0.01),
            (0.1, 0.01),
            (0.03, 0.01),
        ),
        base='cift',
        bs=0.7,
        tolk=1.0,
        r0=0.01,
        rb=0.3,
        sol=True,
        mit=300,
        kap=20.0,
        pk=0.5,
        H2=(0.08, 0.15, 0.3, 0.5),
        m2=5.0,
        nscr=120,
        Bp=32,
        pev=True,
        aug=0.1,
        pairs=True,
        share=True,
        dev=True,
        ulam=0.02,
        naug=1000,
        zmin=2.0,
    ):
        s.__dict__.update(
            r0=r0,
            rb=rb,
            sol=sol,
            mit=mit,
            tolk=tolk,
            base=base,
            bs=bs,
            H2=H2,
            m2=m2,
            nscr=nscr,
            Bp=Bp,
            pev=pev,
            B=B,
            G=G,
            m=m,
            H1=H1,
            maxpair=maxpair,
            LAM=LAM,
            kap=kap,
            pk=pk,
            aug=aug,
            pairs=pairs,
            share=share,
            dev=dev,
            ulam=ulam,
            naug=naug,
            zmin=zmin,
        )

    # ---- bins
    @staticmethod
    def cuts(x, B):
        x = x[~np.isnan(x)]
        u, c = np.unique(x, return_counts=True)
        if len(u) <= B:
            return (u[1:] + u[:-1]) / 2
        big = c >= len(x) / B
        rem = len(x) - c[big].sum()
        rb = max(B - big.sum(), 1)
        t = rem / rb
        E = []
        ac = 0
        for i in range(len(u) - 1):  # a value that occurs often gets a bin of its own
            if not big[i]:
                rem -= c[i]
            ac += c[i]
            if big[i] or ac >= t or big[i + 1]:
                E.append((u[i] + u[i + 1]) / 2)
                if not big[i] and ac >= t:
                    rb -= 1
                    t = rem / max(rb, 1)
                ac = 0
        return np.array(E)

    @staticmethod
    def dig(X, cuts):
        O = np.empty(X.shape, np.int32)
        for j, c in enumerate(cuts):
            O[:, j] = np.searchsorted(c, X[:, j], 'left' if 0 else 'right')
        O[np.isnan(X)] = -1
        return O

    def fit(s, X, y, K=None):
        X = np.asarray(X, float)
        K = s.K = int(K or y.max() + 1)
        n, p = X.shape
        s.p = p
        y = np.asarray(y).astype(np.uint16)
        Y = np.eye(K)[y]
        s.pi = (Y.sum(0) + 1e-9) / n
        s.lp = np.log(s.pi)
        s.c1 = [s.cuts(X[:, j], s.B) for j in range(p)]
        b1 = s.dig(X, s.c1)
        obs = b1 >= 0
        nb = [len(c) + 1 for c in s.c1]
        s.off = np.r_[0, np.cumsum(nb)]
        nc = int(s.off[-1])
        # 1) evidence tables of single features: smoothed counts, own label left out (Eq. 2)
        Ef = np.zeros((nc, K))
        El = np.zeros((nc, K, K), np.float32)
        s0 = np.zeros(p)
        s.h = np.zeros(p)
        As = np.linspace(0.05, 1.5, 15)
        for j in range(p):
            o = obs[:, j]
            N = np.zeros((nb[j], K))
            np.add.at(N, (b1[o, j], y[o]), 1)
            t = N.sum(1)
            r = (np.cumsum(t) - t / 2) / max(t.sum(), 1)
            z = norm.ppf(np.clip(r, 0.5 / (n + 1), 1 - 0.5 / (n + 1)))
            best = None
            for h in s.H1:
                A = np.exp(-((z[:, None] - z[None]) ** 2) / (2 * h * h)) @ N
                AL = np.maximum(A[:, None] - np.eye(K)[None], 0)
                e = np.log((AL + s.m * s.pi) / (AL.sum(2, keepdims=True) + s.m) / s.pi)
                e -= e.mean(2, keepdims=True)

                def L(a):
                    F = s.lp + a * e
                    F = F - F.max(2, keepdims=True)
                    q = np.exp(F)
                    q /= q.sum(2, keepdims=True)
                    return -(N * np.log(np.maximum(q[:, np.arange(K), np.arange(K)], 1e-12))).sum()

                l = L(1.0)
                if best is None or l < best[0]:
                    best = (l, h, e, A, L)
            l, h, e, A, L = best
            s.h[j] = h
            f = np.log((A + s.m * s.pi) / (A.sum(1, keepdims=True) + s.m) / s.pi)
            f -= f.mean(1, keepdims=True)
            a, b = s.off[j], s.off[j + 1]
            Ef[a:b] = f
            El[a:b] = e
            s0[j] = As[np.argmin([L(v) for v in As])]
        # basis of the linear trend of the correction: normal score and standardized raw value
        ZB = np.zeros((nc, 2))
        s._z1 = [None] * p
        for j in range(p):
            o = obs[:, j]
            a, b = s.off[j], s.off[j + 1]
            t = np.bincount(b1[o, j], minlength=b - a).astype(float)
            x = np.clip((X[o, j] - X[o, j].mean()) / (X[o, j].std() + 1e-12), -5, 5)
            ZB[a:b, 0] = norm.ppf(np.clip((np.cumsum(t) - t / 2) / max(t.sum(), 1), 0.5 / (n + 1), 1 - 0.5 / (n + 1)))
            s._z1[j] = ZB[a:b, 0].copy()
            ZB[a:b, 1] = np.bincount(b1[o, j], x, b - a) / np.maximum(t, 1)
        # 2) overlap within the classes -> sharing matrix M (Eq. 3)
        ix = np.where(obs, b1 + s.off[:-1], 0).astype(np.int32)
        R = El[ix, y[:, None]].astype(np.float32) * s0[None, :, None].astype(np.float32)
        O = obs.astype(np.float32)
        G = np.zeros((p, p))
        for k in range(K):
            i = y == k
            if not i.any():
                continue
            Q = R[i]
            Oi = O[i]
            Q = (Q - (Q * Oi[:, :, None]).sum(0) / np.maximum(Oi.sum(0), 1)[:, None]) * Oi[:, :, None]
            for c in range(K):
                G += Q[:, :, c].T @ Q[:, :, c]
        dg = np.maximum(np.diag(G), 1e-9)
        s.M = np.clip(G / dg[None], 0, None)
        np.fill_diagonal(s.M, 1)
        if not s.share:
            s.M = np.eye(p)
        s.Ef = Ef
        s.s0 = s0
        rg = np.random.default_rng(0)
        # 3) masked copies of the training rows
        Ob = [obs]
        rows = [np.arange(n)]
        sw = [np.ones(n)]
        for q in ((0.3, 0.6) if s.aug > 0 and p > 1 else ()):
            r = np.arange(n) if n <= s.naug else np.sort(rg.permutation(n)[: s.naug])
            Ob.append(obs[r] & (rg.random((len(r), p)) >= q))
            rows.append(r)
            sw.append(np.full(len(r), s.aug * n / len(r)))
        s._ = dict(
            X=X,
            y=y,
            n=n,
            rows=np.concatenate(rows),
            sw=np.concatenate(sw),
            Ob=np.concatenate(Ob),
            ix=ix,
            El=El,
            nc=nc,
            ZB=ZB,
            fc=np.repeat(np.arange(p), nb),
        )
        d = s._
        nf = 5 if n <= 1000 and K <= 4 else 3
        cl = np.bincount(y, minlength=K)
        fo = np.zeros(n, np.int8)
        if cl[cl > 0].min() >= nf:
            sp = StratifiedKFold(nf, shuffle=True, random_state=1).split(X, y)
        else:
            from sklearn.model_selection import KFold

            sp = KFold(nf, shuffle=True, random_state=1).split(X)
        for f, (_, b) in enumerate(sp):
            fo[b] = f
        d.update(fo=fo, nf=nf)
        s.pr = []
        s.c2 = None
        s.z1 = None
        r1 = s.cvfit([], None)
        s.r1 = r1
        if s.pairs and p > 1:
            s.screen(r1['oof'])
            if s.pr:
                r2 = s.cvfit(s.pr, r1)
                s.r2 = r2
                if r2['cv0'] >= r1['cv0'] if n > 3000 else r2['cv'] >= r1['cv']:
                    s.pr = []
                    r2 = r1
                s.res = r2
            else:
                s.res = r1
        else:
            s.res = r1
        s.u, s.d, _b, _d = s.final(s.res)
        if s.pr:
            s.yay()
        s.cv = s.res['cv']
        s.lam = s.res['lam']
        s.Lp = s.occ = s.pin = s._z1 = None
        del s._
        s.r1 = s.r2 = s.res = None
        return s

    def yay(s):
        out = [s.d[: s.off[-1]]]
        po = []
        n0 = int(s.off[-1])
        for t, (o, (oc, gi, gj)) in enumerate(zip(s.poff, s.occ)):
            T = np.zeros((gi * gj, s.K))
            T[oc] = s.d[o : o + len(oc)]
            M = np.zeros(gi * gj, bool)
            M[oc] = True
            T = T.reshape(gi, gj, s.K)
            M = M.reshape(gi, gj)
            Q = T.copy()
            for _ in range(60):  # empty cells take the mean of their neighbors
                P_ = np.pad(Q, ((1, 1), (1, 1), (0, 0)), mode='edge')
                A = (P_[:-2, 1:-1] + P_[2:, 1:-1] + P_[1:-1, :-2] + P_[1:-1, 2:]) / 4
                Q = np.where(M[:, :, None], T, A)
            po.append(n0)
            n0 += gi * gj
            out.append(Q.reshape(-1, s.K))
        s.d = np.ascontiguousarray(np.vstack(out))
        s.poff = po

    def wt(s, Ob, pr, M=None):
        A = Ob.astype(np.float32)
        if pr:
            q = np.array(pr)
            A = np.hstack([A, (Ob[:, q[:, 0]] & Ob[:, q[:, 1]]).astype(np.float32)])
        M = (s.M if M is None else M).astype(np.float32)
        N = np.maximum(A @ M, 1)
        w = np.ascontiguousarray((A / N).astype(np.float32))
        return w, (
            np.ascontiguousarray((A * N / np.maximum(M.sum(0), 1)).astype(np.float32)) if s.sol else w
        )  # evidence: 1/n(S); correction: n(S)/n(P)

    def design(s, pr):
        d = s._
        p = s.p
        ix = d['ix']
        ne_a = []
        ne_b = []
        we = []
        for j in range(p):
            a, b = s.off[j], s.off[j + 1]
            ne_a.append(np.arange(a, b - 1))
            ne_b.append(np.arange(a + 1, b))
            we.append(np.minimum(0.07 / np.maximum(np.diff(d['ZB'][a:b, 0]), 0.02), 1))
        nc = d['nc']
        I = [ix]
        s.poff = []
        G = s.G
        pw = np.ones(nc)
        s.occ = []
        for i, j in pr:  # only occupied cells are solved; gaps in a row or column are bridged
            gi, gj = len(s.c2[i]) + 1, len(s.c2[j]) + 1
            ok = (d['b2'][:, i] >= 0) & (d['b2'][:, j] >= 0)
            c = np.where(ok, d['b2'][:, i] * gj + d['b2'][:, j], -1)
            oc = np.unique(c[ok])
            mp = np.full(gi * gj + 1, -1)
            mp[oc] = np.arange(len(oc))
            s.poff.append(nc)
            s.occ.append((oc, gi, gj))
            I.append(np.where(ok, nc + mp[c], 0)[:, None].astype(np.int32))
            r_, c_ = oc // gj, oc % gj
            for od, g1, z in ((np.arange(len(oc)), r_, s.z2[j][c_]), (np.lexsort((r_, c_)), c_, s.z2[i][r_])):
                A, B = od[:-1], od[1:]
                k = g1[A] == g1[B]
                A, B = A[k], B[k]
                ne_a.append(nc + A)
                ne_b.append(nc + B)
                we.append(np.minimum(0.07 / np.maximum(z[B] - z[A], 0.02), 1))
            nc += len(oc)
            pw = np.r_[pw, np.full(len(oc), s.pk)]
        idx = np.hstack(I)[d['rows']].astype(np.int32)
        w, wd = s.wt(d['Ob'], pr, s.M2 if pr else s.M)
        ea = np.concatenate(ne_a).astype(np.int32)
        return dict(
            idx=np.ascontiguousarray(idx),
            w=w,
            wd=wd,
            nc=nc,
            ea=ea,
            eb=np.concatenate(ne_b).astype(np.int32),
            we=np.concatenate(we),
            pw=pw,
            J=idx.shape[1],
        )

    def solve(s, D, sw, lam, x0, tol=1e-6):
        d = s._
        n = len(sw)
        K = s.K
        nc = D['nc']
        J = D['J']
        yy = d['yy']
        N = sw.sum()
        El = D['El']
        gu = np.zeros(J)
        gd = np.zeros((nc, K))
        lam, ulm = lam
        S00 = D['s0']
        ZB = d['ZB']
        m = ZB.shape[1]
        n1 = d['nc']
        off = s.off[:-1]
        fc = d['fc']
        p = s.p
        nb = p * m * K
        lamv = lam * D['pw'] * s.r0
        we = lam * s.kap * D['we'] * D['pw'][D['ea']]
        ul = 2 * ulm * N / J
        lb = lam * s.rb
        sc = sw.sum() / D['Hn']
        deg = np.bincount(D['ea'], we, nc) + np.bincount(D['eb'], we, nc)
        S = 1 / np.sqrt(D['H'] * sc + lamv + deg + 1e-9)[:, None]
        Su = 1 / np.sqrt(D['Hu'] + ul)
        Sb = 1 / np.sqrt(D['Hb'] * sc + lb)[:, :, None]
        Kv = 1 if K == 2 else K
        ex = (lambda A: np.concatenate([-A, A], -1)) if K == 2 else (lambda A: A)
        re_ = (lambda G: G[..., 1:] - G[..., :1]) if K == 2 else (lambda G: G)
        nb = p * m * Kv
        T = np.zeros((nc, K))

        def ac(v):
            be = ex(v[J : J + nb].reshape(p, m, Kv) * Sb)
            dd = np.ascontiguousarray(ex(v[J + nb :].reshape(nc, Kv) * S))
            T = dd.copy()
            B_ = be[fc]
            T[:n1] += ZB[:, :1] * B_[:, 0] + ZB[:, 1:] * B_[:, 1]
            return S00 + v[:J] * Su, be, dd, T

        def f(v):
            u, be, dd, T = ac(v)
            L = (
                _L.lg2(
                    n,
                    J,
                    _p(D['idx']),
                    _p(D['ev2']),
                    _p(D['wd']),
                    _p(yy),
                    _p(sw),
                    _d(s.lp[1] - s.lp[0]),
                    _p(u),
                    _p(T),
                    nc,
                    _p(gu),
                    _p(gd),
                    _p(D['tmp']),
                )
                if K == 2
                else _L.lg(
                    n,
                    J,
                    K,
                    _p(D['idx']),
                    _p(D['w']),
                    _p(D['wd']),
                    _p(yy),
                    _p(sw),
                    _p(s.lp),
                    _p(u),
                    _p(El),
                    _p(T),
                    nc,
                    _p(gu),
                    _p(gd),
                    None,
                )
            )
            gb = np.stack([np.add.reduceat(gd[:n1] * ZB[:, [q]], off, 0) for q in range(m)], 1) + lb * be
            L += 0.5 * lb * (be * be).sum()
            L += _L.pen(nc, K, _p(lamv), _p(dd), len(we), _p(D['ea']), _p(D['eb']), _p(we), _p(gd))
            r = u - S00
            L += 0.5 * ul * (r @ r)
            return L / N, np.concatenate([(gu + ul * r) * Su, (re_(gb) * Sb).ravel(), (re_(gd) * S).ravel()]) / N

        v0 = (
            np.zeros(J + nb + nc * Kv)
            if x0 is None
            else np.concatenate([(x0[0] - S00) / Su, (x0[2][..., -Kv:] / Sb).ravel(), (x0[3][:, -Kv:] / S).ravel()])
        )
        x, s.nit = lbfgs(f, v0, s.mit, ftol=tol * s.tolk)
        u, be, dd, T = ac(x)
        return u, np.ascontiguousarray(T), be, dd

    def probs(s, D, x, m):
        d = s._
        P = np.zeros((m, s.K))
        sw = np.zeros(m)
        _L.lg(
            m,
            D['J'],
            s.K,
            _p(D['idx']),
            _p(D['w']),
            _p(D['wd']),
            _p(d['yy']),
            _p(sw),
            _p(s.lp),
            _p(x[0]),
            _p(D['El']),
            _p(x[1]),
            D['nc'],
            None,
            None,
            _p(P),
        )
        return P

    def foldE(s, f, pr):
        """Evidence tables from the training folds only: leave-one-out for training rows, full for validation rows."""
        d = s._
        K = s.K
        tr = d['fo'] != f
        y = d['y'].astype(int)
        b1 = d['ix'] - s.off[:-1]
        ob = d['Ob'][: d['n']]
        nc = d['nc']
        L1 = np.zeros((nc, K, K), np.float32)
        F1 = np.zeros((nc, K))
        ey = np.eye(K)[None]
        for j in range(s.p):
            a, b = s.off[j], s.off[j + 1]
            o = ob[:, j] & tr
            N = np.bincount(b1[o, j] * K + y[o], minlength=(b - a) * K).reshape(-1, K).astype(float)
            z = s._z1[j]
            A = np.exp(-((z[:, None] - z[None]) ** 2) / (2 * s.h[j] ** 2)) @ N
            AL = np.maximum(A[:, None] - ey, 0)
            e = np.log((AL + s.m * s.pi) / (AL.sum(2, keepdims=True) + s.m) / s.pi)
            L1[a:b] = e - e.mean(2, keepdims=True)
            g = np.log((A + s.m * s.pi) / (A.sum(1, keepdims=True) + s.m) / s.pi)
            F1[a:b] = g - g.mean(1, keepdims=True)
        L = [L1]
        Fu = [F1]
        for t, ((i, j), r, h, (c, ok, P)) in enumerate(s.pin if pr else ()):
            zi, zj = s.z2[i], s.z2[j]
            gi, gj = len(zi), len(zj)
            C = gi * gj
            q = tr[ok]
            N = np.bincount(c[q] * K + y[ok][q], minlength=C * K).reshape(C, K).astype(float)
            X = np.stack([np.bincount(c[q], P[q, k], C) for k in range(K)], 1)
            F = np.zeros((C, K))
            Lo = np.zeros((C, K, K), np.float32)
            _L.pairev(
                gi, gj, K, _p(zi), _p(zj), _d(r), _d(h), _p(N), _p(np.ascontiguousarray(X)), _d(s.m2), _p(F), _p(Lo)
            )
            oc = s.occ[t][0]
            L.append(Lo[oc])
            Fu.append(F[oc])
        L = np.ascontiguousarray(np.concatenate(L))
        Fu = np.concatenate(Fu)
        return L, np.ascontiguousarray(np.repeat(Fu[:, None], K, 1).astype(np.float32))

    def cvfit(s, pr, prev):
        d = s._
        K = s.K
        n = d['n']
        D = s.design(pr)
        d['yy'] = d['y'][d['rows']]
        D['El'] = np.zeros((D['nc'], K, K), np.float32)
        D['El'][: d['nc']] = d['El']
        D['s0'] = s.s0
        if pr:
            D['El'][d['nc'] :] = np.concatenate([s.Lp[o0 + oc] for o0, (oc, _, _) in zip(s.eoff, s.occ)])
            D['s0'] = np.r_[s.s0, s.sp]
        h = (s.pi * (1 - s.pi)).mean()
        H = np.zeros(D['nc'])
        np.add.at(H, D['idx'].ravel(), (D['wd'] ** 2 * d['sw'][:, None].astype(np.float32)).ravel())
        D['H'] = H * h
        D['Hn'] = d['sw'].sum()
        D['Hb'] = np.stack([np.add.reduceat(D['H'][: d['nc']] * d['ZB'][:, q] ** 2, s.off[:-1]) for q in range(2)], 1)
        D['Hu'] = (
            np.array(
                [
                    d['sw'] @ (D['w'][:, j] ** 2 * (D['El'][D['idx'][:, j], d['yy']] ** 2).mean(1))
                    for j in range(D['J'])
                ]
            )
            * h
            * K
        )
        if K == 2:
            e = D['El'][D['idx'], d['yy'][:, None]]
            D['ev2'] = np.ascontiguousarray((e[:, :, 1] - e[:, :, 0]) * D['w'])
            D['tmp'] = np.zeros(2 * D['nc'])
        fr = d['fo'][d['rows']]
        LAM = s.LAM
        sc = np.zeros((len(LAM), d['nf']))
        OO = np.zeros((len(LAM), n, K))
        m = len(fr)
        F = range(1 if n > 3000 and pr else d['nf'])
        xs = [None] * d['nf']
        sc += np.inf
        bl = np.inf
        bad = 0
        wtot = sum(d['sw'][fr == f].sum() for f in F)
        EF = {}

        def tek(f, lam, x0):
            if f not in EF:
                L, V = s.foldE(f, pr)
                e = L[D['idx'], d['yy'][:, None]] if K == 2 else None
                EF[f] = (L, V, np.ascontiguousarray((e[:, :, 1] - e[:, :, 0]) * D['w']) if K == 2 else None)
            L, V, ev = EF[f]
            Df = dict(D, El=L, ev2=ev)
            x = s.solve(Df, np.where(fr == f, 0, d['sw']), lam, x0, tol=1e-5)
            P = s.probs(dict(D, El=V), x, m)
            te = fr == f
            return x, P, -(d['sw'][te] * np.log(np.maximum(P[te, d['yy'][te]], 1e-12))).sum()

        for l, lam in enumerate(LAM):
            for f in F:
                xs[f], P, sc[l, f] = tek(f, lam, xs[f])
                o = np.where(d['fo'] == f)[0]
                OO[l, o] = P[o]
            v = sc[l, list(F)].sum()
            bad = 0 if v < bl else bad + 1
            bl = min(bl, v)
            if bad >= 2 and pr:
                break
        t = sc[:, list(F)].sum(1) / wtot
        l = int(t.argmin())
        if not pr and s.pairs:
            for f in range(len(F), d['nf']):
                _, P, _ = tek(f, LAM[l], None)
                o = np.where(d['fo'] == f)[0]
                OO[l, o] = P[o]
        return dict(cv=t[l], cv0=float(np.min(sc[:, 0])), lam=LAM[l], oof=OO[l], D=D, pr=pr, path=t)

    def final(s, r):
        return s.solve(r['D'], s._['sw'], r['lam'], None, tol=1e-7)

    def screen(s, P):
        d = s._
        X = d['X']
        n, p = X.shape
        K = s.K
        y = d['y']
        s.c2 = [s.cuts(X[:, j], s.G) for j in range(p)]
        b2 = s.dig(X, s.c2)
        Gm = max(len(c) + 1 for c in s.c2)
        R = (np.eye(K)[y] - P).astype(np.float32)
        H = (P * (1 - P)).astype(np.float32)
        I, J = np.triu_indices(p, 1)
        I = I.astype(np.int32)
        J = J.astype(np.int32)
        b8 = np.ascontiguousarray(b2.astype(np.int8))
        out = np.zeros((2, len(I)))
        for t, lam in enumerate((3.0, 20.0)):
            _L.scan(
                n, p, Gm, K, d['nf'], _p(b8), _p(R), _p(H), _p(d['fo']), len(I), _p(I), _p(J), _d(lam), _p(out[t])
            )
        od = np.argsort(-out.max(0))[: max(s.nscr, int(1.5e8 / min(n, 1024) ** 2))]
        s.c2 = [s.cuts(X[:, j], s.Bp) for j in range(p)]
        b2 = s.dig(X, s.c2)
        d['b2'] = b2
        Z = []
        for j in range(p):
            t = np.bincount(b2[b2[:, j] >= 0, j], minlength=len(s.c2[j]) + 1)
            Z.append(norm.ppf(np.clip((np.cumsum(t) - t / 2) / max(t.sum(), 1), 0.5 / (n + 1), 1 - 0.5 / (n + 1))))
        s.z2 = Z
        zz = np.column_stack([np.where(b2[:, j] >= 0, Z[j][b2[:, j]], np.nan) for j in range(p)])
        lP = np.log(np.maximum(P, 1e-12))
        EE = d['El'][d['ix'], y[:, None]]
        L0 = -lP[np.arange(n), y]
        res = []
        for q in od:
            i, j = int(I[q]), int(J[q])
            ok = (b2[:, i] >= 0) & (b2[:, j] >= 0)
            gi, gj = len(Z[i]), len(Z[j])
            c = b2[ok, i] * gj + b2[ok, j]
            C = gi * gj
            N = np.zeros((C, K))
            if s.base == 'cift':
                P = soft(s.lp + s.bs * (EE[:, i] + EE[:, j])).astype(float)
                lP = np.log(np.maximum(P, 1e-12))
                L0 = -lP[np.arange(n), y]
            np.add.at(N, (c, y[ok]), 1.0)
            Ex = np.stack([np.bincount(c, P[ok, k], C) for k in range(K)], 1)
            r = np.corrcoef(zz[ok, i], zz[ok, j])[0, 1] if ok.sum() > 2 else 0.0
            r = float(np.clip(np.nan_to_num(r), -0.95, 0.95))
            best = None
            oc, ci = np.unique(c, return_inverse=True)
            no = len(oc)
            zi = Z[i][oc // gj]
            zj = Z[j][oc % gj]
            No = np.ascontiguousarray(N[oc])
            Xo = np.ascontiguousarray(Ex[oc])
            yo = y[ok].astype(int)
            ar = np.arange(len(c))
            for h in s.H2:
                Lo = np.zeros((no, K, K), np.float32)
                _L.pairgain(no, K, _p(zi), _p(zj), _d(r), _d(h), _p(No), _p(Xo), _d(s.m2), _p(Lo))
                e = Lo[ci, yo]
                for a in (0.5, 1.0):
                    v = lP[ok] + a * e
                    v = L0[ok] + v[ar, yo] - np.log(np.exp(v).sum(1))
                    g = v.sum()
                    if best is None or g > best[0]:
                        best = (g, v, h, a)
            g, v, h, a = best
            if g > s.zmin * v.std() * np.sqrt(len(v)) and g > 0:
                res.append((g, (i, j), a, r, h, N, Ex, (c, ok, P[ok].copy())))
        res.sort(key=lambda t: -t[0])
        res = res[: s.maxpair]
        s.pr = [t[1] for t in res]
        if not res:
            return
        s.pin = [(t[1], t[3], t[4], t[7]) for t in res]
        for t, (g, (i, j), a, r, h, N, Ex, _) in enumerate(res):
            gi, gj = len(Z[i]), len(Z[j])
            C = gi * gj
            F = np.zeros((C, K))
            Lo = np.zeros((C, K, K), np.float32)
            _L.pairev(
                gi,
                gj,
                K,
                _p(Z[i]),
                _p(Z[j]),
                _d(r),
                _d(h),
                _p(N),
                _p(np.ascontiguousarray(Ex)),
                _d(s.m2),
                _p(F),
                _p(Lo),
            )
            res[t] = (g, (i, j), a, F, Lo)
        s.eoff = np.r_[0, np.cumsum([len(t[3]) for t in res])][:-1]
        s.Fp = np.concatenate([t[3] for t in res])
        s.Lp = np.concatenate([t[4] for t in res])
        s.sp = np.array([t[2] for t in res])
        if not s.pev:
            s.Fp *= 0
            s.Lp *= 0
            s.sp *= 0
        # joint overlap matrix of single and two-way tables
        J_ = p + len(s.pr)
        O = np.hstack([b2 >= 0, np.stack([(b2[:, i] >= 0) & (b2[:, j] >= 0) for i, j in s.pr], 1)]).astype(np.float32)
        G = np.zeros((J_, J_))
        o = 0
        ii = []
        for i, j in s.pr:
            gj = len(Z[j])
            ii.append(np.where((b2[:, i] >= 0) & (b2[:, j] >= 0), o + b2[:, i] * gj + b2[:, j], 0))
            o += len(Z[i]) * gj
        R = np.concatenate(
            [
                d['El'][d['ix'], y[:, None]] * s.s0[None, :, None],
                s.Lp[np.stack(ii, 1), y[:, None]] * s.sp[None, :, None],
            ],
            1,
        ).astype(np.float32)
        s.M2 = s.over(R, O, y)

    def over(s, R, O, y):
        J = R.shape[1]
        G = np.zeros((J, J))
        for k in range(s.K):
            i = y == k
            if not i.any():
                continue
            Q = R[i]
            Oi = O[i]
            Q = (Q - (Q * Oi[:, :, None]).sum(0) / np.maximum(Oi.sum(0), 1)[:, None]) * Oi[:, :, None]
            for c in range(s.K):
                G += Q[:, :, c].T @ Q[:, :, c]
        M = np.clip(G / np.maximum(np.diag(G), 1e-9)[None], 0, None)
        np.fill_diagonal(M, 1)
        return M if s.share else np.eye(J)

    def predict_proba(s, X):
        X = np.asarray(X, float)
        b = s.dig(X, s.c1)
        obs = b >= 0
        I = [np.where(obs, b + s.off[:-1], 0)]
        if s.pr:
            b2 = s.dig(X, s.c2)
            for (i, j), o in zip(s.pr, s.poff):
                I.append(
                    np.where((b2[:, i] >= 0) & (b2[:, j] >= 0), o + b2[:, i] * (len(s.c2[j]) + 1) + b2[:, j], 0)[
                        :, None
                    ]
                )
        idx = np.ascontiguousarray(np.hstack(I).astype(np.int32))
        w, wd = s.wt(obs, s.pr, s.M2 if s.pr else s.M)
        Ef = np.ascontiguousarray(np.vstack([s.Ef, s.Fp]) if s.pr else s.Ef)
        n = len(X)
        P = np.zeros((n, s.K))
        _L.pr(n, idx.shape[1], s.K, _p(idx), _p(w), _p(wd), _p(s.lp), _p(s.u), _p(Ef), _p(s.d), _p(P))
        return P

"""Weighted naive Bayes after WANBIA-CLL (Zaidi et al., JMLR 14, 2013), the closest structural relative of EVIDA.

score_k = log pi_k + sum over known features j of w_j * log P(x_j | k);  one weight per feature, learned by minimising the conditional log loss.
Added in favour of the rival: number of bins and a ridge penalty towards w = 1 are tuned, one temperature is learned out of fold, and for incomplete
new persons the weights are retrained on the training rows plus two masked copies, with selection on the masked copies only (as for all other rivals).
python wanbia.py
"""
import os, sys, glob, pickle, time
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v] = '1'
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from sklearn.model_selection import StratifiedKFold
ROOT = os.environ['CS_WORKDIR'] + '/.cache'; OUT = ROOT + '/makale/wan'
BINS, RIDGE = (3, 5, 8, 16), (.01, 1., 10., 100.)
clip = lambda P: np.clip(P, 1e-6, 1)
loss = lambda P, y: float(-np.log(clip(P[np.arange(len(y)), y])).mean())
def soft(F): F = np.exp(F - F.max(-1, keepdims=True)); return F / F.sum(-1, keepdims=True)


class WANBIA:
    def __init__(s, bins, ridge): s.bins, s.ridge = bins, ridge
    def tables(s, X, y, K):
        """bins and naive Bayes tables; a feature with at most 10 distinct values keeps one bin per value"""
        s.K = K; s.lp = np.log((np.bincount(y, minlength=K) + 1e-9) / len(y)); s.cut = []; s.tab = []
        for j in range(X.shape[1]):
            o = ~np.isnan(X[:, j]); x = X[o, j]; u = np.unique(x); c = (u[1:] + u[:-1]) / 2 if len(u) <= max(10, s.bins) else np.unique(np.quantile(x, np.linspace(0, 1, s.bins + 1)[1:-1]))
            b = np.searchsorted(c, x, 'right'); N = np.zeros((len(c) + 1, K)); np.add.at(N, (b, y[o]), 1); s.cut.append(c); s.tab.append(np.log((N + 1 / len(N)) / (N.sum(0) + 1)))
        return s
    def terms(s, X):
        T = np.zeros((X.shape[1], len(X), s.K))
        for j, (c, t) in enumerate(zip(s.cut, s.tab)): o = ~np.isnan(X[:, j]); T[j, o] = t[np.searchsorted(c, X[o, j], 'right')]
        return T
    def weights(s, T, y, w0=None):
        n, p = len(y), len(T); Y = np.eye(s.K)[y]
        def f(w):
            F = s.lp + np.tensordot(w, T, 1); F = F - F.max(1, keepdims=True); S = np.exp(F); Z = S.sum(1, keepdims=True); P = S / Z
            return -(F[np.arange(n), y] - np.log(Z[:, 0])).sum() + s.ridge * ((w - 1) ** 2).sum(), np.tensordot(T, P - Y, ([1, 2], [0, 1])) + 2 * s.ridge * (w - 1)
        s.w = minimize(f, np.ones(p) if w0 is None else w0, jac=True, method='L-BFGS-B', bounds=[(0, None)] * p, options=dict(maxiter=300)).x; return s
    def proba(s, T): return soft(s.lp + np.tensordot(s.w, T, 1))


def tune(X, y, K, copies, Q):
    """three inner folds; all copies of a row stay together; choice and temperature from the masked copies when there are any"""
    n = len(y) // copies; fo = np.zeros(n, int)
    for i, (_, b) in enumerate(StratifiedKFold(3, shuffle=True, random_state=7).split(np.zeros(n), y[:n])): fo[b] = i
    fo = np.tile(fo, copies); use = np.arange(len(y)) >= (n if copies > 1 else 0); best = None
    for b in BINS:
        O = {r: np.zeros((len(y), K)) for r in RIDGE}
        for i in range(3):
            a = fo != i; m = WANBIA(b, None).tables(X[a], y[a], K); Ta, Tb = m.terms(X[a]), m.terms(X[~a]); w = None
            for r in sorted(RIDGE, reverse=True): m.ridge = r; w = m.weights(Ta, y[a], w).w; O[r][~a] = m.proba(Tb)
        for r in RIDGE:
            v = loss(O[r][use], y[use])
            if best is None or v < best[0] - 1e-12: best = (v, b, r, O[r][use])
    _, b, r, O = best; l = np.log(clip(O)); tt = float(np.exp(minimize_scalar(lambda a: loss(soft(l * np.exp(a)), y[use]), bounds=(-2.5, 2.5), method='bounded').x))
    m = WANBIA(b, r).tables(X, y, K); m.weights(m.terms(X), y)
    return {k: soft(tt * np.log(clip(m.proba(m.terms(q))))) for k, q in Q.items()}, dict(bins=b, ridge=r, tt=tt, w=m.w)


def job(path):
    name = os.path.basename(path)[:-4]; out = f'{OUT}/{name}.pkl'
    if os.path.exists(out): return
    try:
        z = np.load(path); K = int(z['K']); t = time.time(); P, a = tune(z['Xa'], z['ya'], K, 1, {'eksiksiz': z['q_0']}); t = time.time() - t
        P2, b = tune(z['Xg'], z['yg'], K, 3, {k: z['q_' + k] for k in ('mcar3', 'mcar6', 'mar3')}); P.update(P2)
        pickle.dump(dict(P=P, y=z['yb'], prm=(a, b), T=t), open(out + '.t', 'wb')); os.replace(out + '.t', out)
    except Exception as e: open(OUT + '_errors.txt', 'a').write(f'{name} {e!r}\n'[:300])


if __name__ == '__main__':
    from joblib import Parallel, delayed
    os.makedirs(OUT, exist_ok=True); fs = sorted(glob.glob(ROOT + '/in5/*.npz'), key=lambda f: (int(f[:-4].rsplit('__', 1)[1]), f))
    if len(sys.argv) > 1: fs = fs[::int(sys.argv[1])]
    t = time.time(); Parallel(n_jobs=2, batch_size=1)(delayed(job)(f) for f in fs); print(len(fs), round((time.time() - t) / 60, 1), 'min', flush=True)

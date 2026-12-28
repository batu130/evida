"""Sensitivity check for the on-demand submodels: penalty (and knots) chosen on masked rows instead of complete rows. First outer fold only.

For every grid point the submodels are refitted for the same 200 masked training rows that teach the temperature (100 with 30%, 100 with 60%
hidden), out of fold; the grid point with the lowest log loss is used. Everything else as in submodels.py.
python submodels_tuned.py
"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from submodels import *
import submodels
OUT2 = ROOT + '/makale/sub2'
GRID = {'LR+': [(None, C) for C in (.001, .01, .1, 1, 10, 100)], 'GAM+': [(k, C) for C in (.001, .01, .1, 1) for k in (4, 8)]}


def job2(a):
    kind, path = a; name = os.path.basename(path)[:-4]; out = f'{OUT2}/{kind}__{name}.pkl'
    if os.path.exists(out): return
    z = np.load(path); X, y, K = z['Xa'], z['ya'], int(z['K']); n = len(y); t0 = time.time()
    try:
        F = is7.katlar(y, n, 1); r = np.random.default_rng(5); Xm = z['Xg'][n:]; pick = np.r_[r.permutation(n)[:100], n + r.permutation(n)[:100]]; best = None; L = {}
        for kn, C in GRID[kind]:
            O = []; T = []
            for i in range(3): q = pick[F[pick % n] == i]; m = Refit(kind, X[F != i], y[F != i], K, kn, C); O.append(m.predict(Xm[q])); T.append(y[q % n])
            O, T = clip(np.vstack(O)), np.concatenate(T); v = L[kn, C] = loss(O, T)
            if best is None or v < best[0]: best = (v, kn, C, O, T)
        _, kn, C, O, T = best; l = np.log(O); tt = float(np.exp(minimize_scalar(lambda a: loss(soft(l * np.exp(a)), T), bounds=(-2.5, 2.5), method='bounded').x))
        m = Refit(kind, X, y, K, kn, C); P = {k: soft(tt * np.log(clip(m.predict(z['q_' + k])))) for k in ('mcar3', 'mcar6', 'mar3')}
        pickle.dump(dict(P=P, y=z['yb'], prm=(kn, C), tt=tt, L=L, T=time.time() - t0), open(out + '.t', 'wb')); os.replace(out + '.t', out)
    except Exception as e: open(OUT2 + '_errors.txt', 'a').write(f'{kind} {name} {e!r}\n'[:300])


if __name__ == '__main__':
    from joblib import Parallel, delayed
    os.makedirs(OUT2, exist_ok=True); fs = sorted(glob.glob(ROOT + '/in5/*__0.npz'))
    for kind in ('LR+', 'GAM+'):
        t = time.time(); Parallel(n_jobs=2, batch_size=1)(delayed(job2)((kind, f)) for f in fs); print(kind, round((time.time() - t) / 60, 1), 'min', flush=True)

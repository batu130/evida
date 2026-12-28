"""Added during internal review: stability of the selected pairs over the outer folds, and size of the learned part of the joint correction.
python review_experiments2.py corrections|stability"""
import os, sys, glob, pickle, time
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v] = '1'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from paper_experiments import EVIDA, SPLITS, ROOT, save
OUT = ROOT + '/makale/rev'; os.makedirs(OUT, exist_ok=True); PT = 10 / np.log(2)


def terms(m, Z):
    """shared-evidence part and learned part of every term of Eq. (1), rows x terms x classes"""
    b = m.dig(Z, m.c1); obs = b >= 0; I = [np.where(obs, b + m.off[:-1], 0)]
    if m.pr:
        b2 = m.dig(Z, m.c2)
        for (i, j), o in zip(m.pr, m.poff): I.append(np.where((b2[:, i] >= 0) & (b2[:, j] >= 0), o + b2[:, i] * (len(m.c2[j]) + 1) + b2[:, j], 0)[:, None])
    I = np.hstack(I); w, wd = m.wt(obs, m.pr, m.M2 if m.pr else m.M); E = np.vstack([m.Ef, m.Fp]) if m.pr else m.Ef; on = (w > 0)[:, :, None]
    return m.u[None, :, None] * w[:, :, None] * E[I] * on, wd[:, :, None] * m.d[I] * on


def corrections(name):
    """first outer fold, two-class sets, up to 100 test persons: effect alone, sharing part and learned part of the joint correction in points"""
    out = f'{OUT}/corr__{name}.pkl'
    if os.path.exists(out): return
    z = np.load(f'{SPLITS}/{name}__0.npz')
    if int(z['K']) != 2: return
    Q = z['q_0']; Q = Q[np.random.default_rng(0).permutation(len(Q))[:100]]; p = Q.shape[1]; m = EVIDA().fit(z['Xa'], z['ya'], 2); d = lambda T: PT * (T[..., 1] - T[..., 0])
    A, B = terms(m, Q); A, B = d(A)[:, :p], d(B)[:, :p]; a, b = np.zeros_like(A), np.zeros_like(B)
    for j in range(p): Z = np.full_like(Q, np.nan); Z[:, j] = Q[:, j]; x, y = terms(m, Z); a[:, j], b[:, j] = d(x)[:, j], d(y)[:, j]
    k = ~np.isnan(Q); save(dict(alone=(a + b)[k], sharing=(A - a)[k], learned=(B - b)[k], person=np.where(k)[0]), out)


def stability(f):
    name, fold = os.path.basename(f)[:-4].rsplit('__', 1); out = f'{OUT}/pairs_of__{name}__{fold}.pkl'
    if os.path.exists(out): return
    z = np.load(f); m = EVIDA().fit(z['Xa'], z['ya'], int(z['K'])); save([tuple(sorted(map(int, q))) for q in m.pr], out)


if __name__ == '__main__':
    from joblib import Parallel, delayed
    names = sorted({os.path.basename(f).rsplit('__', 1)[0] for f in glob.glob(SPLITS + '/*__0.npz')})
    for w in sys.argv[1:]:
        t = time.time(); f, L = (corrections, names) if w == 'corrections' else (stability, sorted(glob.glob(SPLITS + '/*.npz'), key=lambda f: (f[:-4].rsplit('__', 1)[1], f)))
        Parallel(n_jobs=2, batch_size=1)(delayed(f)(j) for j in L); print(w, len(L), round((time.time() - t) / 60, 1), 'min', flush=True)

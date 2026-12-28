"""On-demand submodels: for every new person a logistic regression (or spline GAM) is refitted on the features known for that person.

Same encoding, spline basis, grids and calibration rule as the main logistic regression and GAM rivals; penalty (and knots) tuned on the
complete training data by 3-fold cross-validation; one temperature learned out of fold on masked copies of 200 training rows.
python submodels.py
"""
import os, sys, glob, pickle, time, warnings
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v] = '1'
warnings.filterwarnings('ignore')
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
ROOT = os.environ['CS_WORKDIR'] + '/.cache'; sys.path.insert(0, ROOT)
import is7                                    # imputer and design matrices of the main linear rivals
from is7 import YDoldur, tasarim, GR
OUT = ROOT + '/makale/sub'
clip = lambda P: np.clip(P, 1e-6, 1)
def loss(P, y): return float(-np.log(clip(P[np.arange(len(y)), y])).mean())
def soft(F): F = np.exp(F - F.max(1, keepdims=True)); return F / F.sum(1, keepdims=True)


class Refit:
    """ridge logistic regression on any subset of features, warm-started from the model with all features"""
    def __init__(s, kind, X, y, K, kn, C):
        s.kind, s.K, s.C, s.y = kind, K, C, y; s.imp = YDoldur().fit(X); Z, I = s.imp.transform(X); s.p = X.shape[1]
        A, s.sp = tasarim(kind, s.imp, Z, I, kn); s.kn = kn
        if kind == 'LR+': g = np.concatenate([np.full(1 if u is None else len(u), j) for j, u in enumerate(s.imp.duz)])
        else: g = np.repeat(np.arange(s.p), (A.shape[1] - I.shape[1]) // s.p)
        s.g = np.concatenate([g, np.where(s.imp.gos)[0]]) if I.shape[1] else g
        s.sc = StandardScaler().fit(A); s.A = s.sc.transform(A); s.m = LogisticRegression(C=C, max_iter=400).fit(s.A, y); s.memo = {}
        if K == 2 and len(s.m.classes_) == 2:
            s.B = np.column_stack([s.A, np.ones(len(y))]); s.w0 = np.r_[s.m.coef_[0], s.m.intercept_]; q = 1 / (1 + np.exp(-s.B @ s.w0)); s.H = (s.B * np.maximum(q * (1 - q), 1e-3)[:, None]).T @ s.B
    def sub(s, S):
        c = np.where(S[s.g])[0]
        if s.K != 2: return c, (LogisticRegression(C=s.C, max_iter=400).fit(s.A[:, c], s.y) if len(c) else None)
        c1 = np.r_[c, s.A.shape[1]]; r = np.r_[np.full(len(c), 1 / s.C), 0.]; B = s.B[:, c1]; w = s.w0[c1].copy(); f = lambda w, z: np.logaddexp(0, z).sum() - s.y @ z + .5 * (r * w * w).sum()
        L = cho_factor(s.H[np.ix_(c1, c1)] + np.diag(r + 1e-9)); z = B @ w; F = f(w, z)
        for it in range(60):
            q = 1 / (1 + np.exp(-z)); gr = B.T @ (q - s.y) + r * w
            if np.abs(gr).max() < 1e-4 * len(s.y) ** .5: break
            if it and it % 6 == 0: L = cho_factor((B * np.maximum(q * (1 - q), 1e-6)[:, None]).T @ B + np.diag(r + 1e-9))
            d = cho_solve(L, gr); t = 1.
            while t > 1e-4:
                w2 = w - t * d; z2 = B @ w2; F2 = f(w2, z2)
                if F2 <= F: break
                t *= .5
            else: break
            w, z, F = w2, z2, F2
        return c, w
    def predict(s, X):
        S = ~np.isnan(X); Z, I = s.imp.transform(np.where(S.any(1, keepdims=True), X, X)); A = s.sc.transform(tasarim(s.kind, s.imp, Z, I * 0, s.kn, s.sp)[0]); P = np.zeros((len(X), s.K)); pi = np.bincount(s.y, minlength=s.K) / len(s.y)
        for i in range(len(X)):
            k = S[i].tobytes()
            if k not in s.memo: s.memo[k] = s.sub(S[i])
            c, w = s.memo[k]
            if s.K == 2: z = A[i, c] @ w[:-1] + w[-1]; q = 1 / (1 + np.exp(-z)); P[i] = 1 - q, q
            elif w is None: P[i] = pi
            else: P[i, w.classes_] = w.predict_proba(A[[i]][:, c])[0]
        return P


def job(a):
    kind, path = a; name = os.path.basename(path)[:-4]; out = f'{OUT}/{kind}__{name}.pkl'
    if os.path.exists(out): return
    z = np.load(path); X, y, K = z['Xa'], z['ya'], int(z['K']); n = len(y); t0 = time.time()
    try:
        F = is7.katlar(y, n, 1); best = None; R = is7.dogrusal((kind,), X, y, F, np.ones(n, bool), K, True, {'0': z['q_0']})[kind]; kn, C = R['prm']['kn'], R['prm']['C']
        r = np.random.default_rng(5); Xm = z['Xg'][n:]; O = []; T = []
        pick = np.r_[r.permutation(n)[:100], n + r.permutation(n)[:100]]                 # masked copies (30% and 60%) used only for the temperature
        for i in range(3):
            q = pick[F[pick % n] == i]; m = Refit(kind, X[F != i], y[F != i], K, kn, C); O.append(m.predict(Xm[q])); T.append(y[q % n])
        O, T = clip(np.vstack(O)), np.concatenate(T); l = np.log(O); tt = float(np.exp(minimize_scalar(lambda a: loss(soft(l * np.exp(a)), T), bounds=(-2.5, 2.5), method='bounded').x))
        m = Refit(kind, X, y, K, kn, C); P = {k: soft(tt * np.log(clip(m.predict(z['q_' + k])))) for k in ('mcar3', 'mcar6', 'mar3')}
        pickle.dump(dict(P=P, y=z['yb'], prm=(kn, C), tt=tt, fits=len(m.memo), T=time.time() - t0), open(out + '.t', 'wb')); os.replace(out + '.t', out)
    except Exception as e: open(OUT + '_errors.txt', 'a').write(f'{kind} {name} {e!r}\n'[:300])


if __name__ == '__main__':
    from joblib import Parallel, delayed
    os.makedirs(OUT, exist_ok=True); fs = sorted(glob.glob(ROOT + '/in5/*.npz'), key=lambda f: (int(f[:-4].rsplit('__', 1)[1]), f))
    for kind in ('LR+', 'GAM+'):
        t = time.time(); Parallel(n_jobs=2, batch_size=1)(delayed(job)((kind, f)) for f in fs); print(kind, round((time.time() - t) / 60, 1), 'min', flush=True)

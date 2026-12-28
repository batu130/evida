"""Mechanism and explanation experiments reported in the EVIDA paper.

python paper_experiments.py copies|simulation|ablation|constants
Needs the frozen core (evida.py + compiled evida.c), scikit-learn and interpret.
"""
import os, sys, glob, pickle, time, warnings
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v] = '1'
warnings.filterwarnings('ignore')
import numpy as np
from scipy.stats import norm
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

ROOT = os.environ['CS_WORKDIR'] + '/.cache'
OUT = ROOT + '/makale/out'
SPLITS = ROOT + '/in5'                        # one file per data set and outer fold: training part, test part, masked test parts
_core = {}


def EVIDA(**k):
    if not _core: exec(open(ROOT + '/f/evida.py').read(), _core)
    return _core['EVIDA'](**k)


def logloss(P, y): return float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-6, 1)).mean())
def auc(P, y):
    if P.shape[1] == 2: return float(roc_auc_score(y, P[:, 1]))
    return float(np.mean([roc_auc_score(y == k, P[:, k]) for k in range(P.shape[1]) if 0 < (y == k).sum() < len(y)]))
def logit(P): P = np.clip(P, 1e-9, 1); return np.log(P[:, 1] / P[:, 0])
def save(o, path): pickle.dump(o, open(path + '.t', 'wb')); os.replace(path + '.t', path)


# ------------------------------------------------------------------ glass-box rivals that display one effect per finding
def cv_loss(make, X, y):
    return np.mean([logloss(make().fit(X[a], y[a]).predict_proba(X[b]), y[b]) for a, b in StratifiedKFold(3, shuffle=True, random_state=7).split(X, y)])


class LR:
    """L2 logistic regression; effect of a finding = coefficient x standardised value"""
    def fit(s, X, y):
        mk = lambda C: make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True), StandardScaler(), LogisticRegression(C=C, max_iter=2000))
        s.C = min((.001, .01, .1, 1, 10, 100), key=lambda C: cv_loss(lambda: mk(C), X, y)); s.m = mk(s.C).fit(X, y); return s
    def predict_proba(s, X): return s.m.predict_proba(X)
    def effects(s, X): return s.m[:-1].transform(X) * s.m[-1].coef_[0]


class GAM:
    """cubic-spline additive logistic model with ridge penalty; effect = centred spline of the finding"""
    def fit(s, X, y):
        mk = lambda C, k: make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True), SplineTransformer(n_knots=k, degree=3, knots='quantile'), StandardScaler(), LogisticRegression(C=C, max_iter=2000))
        s.C, s.k = min([(C, k) for C in (.001, .01, .1, 1) for k in (4, 8)], key=lambda t: cv_loss(lambda: mk(*t), X, y)); s.m = mk(s.C, s.k).fit(X, y); s.p = X.shape[1]; return s
    def predict_proba(s, X): return s.m.predict_proba(X)
    def effects(s, X): Z = s.m[:-1].transform(X) * s.m[-1].coef_[0]; return Z.reshape(len(X), s.p, -1).sum(2)


class EBM:
    """explainable boosting machine, package defaults, main effects only; effect = term score"""
    def fit(s, X, y):
        from interpret.glassbox import ExplainableBoostingClassifier as E
        s.m = E(interactions=0, n_jobs=1, random_state=0).fit(X, y); return s
    def predict_proba(s, X): return s.m.predict_proba(X)
    def effects(s, X): return s.m.eval_terms(X)[:, :X.shape[1]]


class EV:
    """EVIDA; effect = log odds with only this finding known minus baseline log odds; total = effect of all findings together"""
    def fit(s, X, y): s.m = EVIDA().fit(X, y, 2); return s
    def predict_proba(s, X): return s.m.predict_proba(X)
    def effects(s, X, cols=None):
        l0 = s.m.lp[1] - s.m.lp[0]; cols = range(X.shape[1]) if cols is None else cols; R = np.zeros((len(X), len(list(cols))))
        for c, j in enumerate(cols): Z = np.full_like(X, np.nan); Z[:, j] = X[:, j]; R[:, c] = logit(s.m.predict_proba(Z)) - l0
        return R
    def total(s, X): return logit(s.m.predict_proba(X)) - (s.m.lp[1] - s.m.lp[0])


MODELS = dict(EVIDA=EV, LR=LR, GAM=GAM, EBM=EBM)


# ------------------------------------------------------------------ 1. exact copies of the most informative finding
def copies(name):
    out = f'{OUT}/copies__{name}.pkl'
    if os.path.exists(out): return
    z = np.load(f'{SPLITS}/{name}__0.npz')
    if int(z['K']) != 2: return
    X, y, Q, t = z['Xa'], z['ya'], z['q_0'], z['yb']; R = {}
    med = np.nanmedian(X, 0); F = np.where(np.isnan(X), med, X)
    s = [abs(roc_auc_score(y, F[:, j]) - .5) if np.isnan(X[:, j]).mean() < .5 and np.nanstd(X[:, j]) > 0 else 0 for j in range(X.shape[1])]; j = int(np.argmax(s))
    ok = ~np.isnan(Q[:, j])
    for m in (0, 1, 3, 7):
        A = np.hstack([X] + [X[:, [j]]] * m); B = np.hstack([Q] + [Q[:, [j]]] * m); c = [j] + list(range(X.shape[1], A.shape[1]))
        for k, M in MODELS.items():
            u = M().fit(A, y); E = u.effects(B, c) if k == 'EVIDA' else u.effects(B)[:, c]
            R[k, m] = dict(effect=np.abs(E[ok]).mean(0), logloss=logloss(u.predict_proba(B), t), signed=E[ok][:, 0])
    save(dict(R=R, finding=j, strength=max(s), n=len(y), p=X.shape[1]), out)


# ------------------------------------------------------------------ 2. simulated patients with a known truth
def world(kind, rho, r):
    """8 findings, two classes, 35% positive. Findings 1-4 share information, findings 5-8 do not."""
    p = 8; d = r.uniform(.4, 1.1, p) * r.choice([-1, 1], p); S = np.eye(p); S[:4, :4] = rho; np.fill_diagonal(S, 1); S0 = S1 = S * np.outer(np.sign(d), np.sign(d))
    if kind == 'stress':                      # class-dependent correlation and spread: the shared-covariance assumption is wrong
        a = np.eye(p); a[:4, :4] = .2; np.fill_diagonal(a, 1); b = np.eye(p); b[:4, :4] = .8; np.fill_diagonal(b, 1); g = np.outer(np.sign(d), np.sign(d)); sd = np.r_[1.3, 1, 1.3, 1, 1.3, 1, 1, 1]
        S0, S1 = a * g, b * g * np.outer(sd, sd)
    return d, S0, S1


def truth(X, d, S0, S1):
    from scipy.stats import multivariate_normal as mvn
    p = len(d); one = np.column_stack([norm.logpdf(X[:, j], d[j], S1[j, j] ** .5) - norm.logpdf(X[:, j], 0, S0[j, j] ** .5) for j in range(p)])
    return one, mvn(d, S1).logpdf(X) - mvn(np.zeros(p), S0).logpdf(X)


def simulation(job):
    kind, rho, n, rep = job; out = f'{OUT}/sim__{kind}_{rho}_{n}_{rep}.pkl'
    if os.path.exists(out): return
    r = np.random.default_rng([{'shared': 1, 'stress': 2}[kind], int(100 * rho), n, rep]); d, S0, S1 = world(kind, rho, r); R = {}
    def draw(m):
        y = (r.random(m) < .35).astype(int); X = np.where(y[:, None] == 1, r.multivariate_normal(d, S1, m), r.multivariate_normal(np.zeros(8), S0, m)); return X, y
    X, y = draw(n); Q, t = draw(1000); one, joint = truth(Q, d, S0, S1); ptrue = 1 / (1 + np.exp(-(joint + np.log(.35 / .65))))
    for k, M in MODELS.items():
        u = M().fit(X, y); E = u.effects(Q); e = dict(perr=float(np.abs(u.predict_proba(Q)[:, 1] - ptrue).mean()))
        T = one if k == 'EVIDA' else one - one.mean(0)            # rivals display centred effects, so they are compared with the centred truth
        E = E if k == 'EVIDA' else E - E.mean(0)
        for g, c in (('shared', slice(0, 4)), ('alone', slice(4, 8))):
            a, b = T[:, c].ravel(), E[:, c].ravel(); big = np.abs(a) >= .25
            e[g] = dict(slope=float((a * b).sum() / (a * a).sum()), r=float(np.corrcoef(a, b)[0, 1]), wrong=float((a[big] * b[big] < 0).mean()), rmse=float(np.sqrt(((a - b) ** 2).mean())))
        if k == 'EVIDA':
            a = one.sum(1) - joint; b = E.sum(1) - u.total(Q); e['overlap'] = dict(slope=float((a * b).sum() / (a * a).sum()), r=float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-9 else np.nan)
        R[k] = e
    save(R, out)


# ------------------------------------------------------------------ 3. ablation, 4. internal constants
FULL = {}
ABLATION = dict(full=FULL, no_sharing=dict(share=False), no_pairs=dict(pairs=False), no_masked_copies=dict(aug=0.),
                no_correction=dict(LAM=((1e5, 10.), (1e5, 1.), (1e5, .1), (1e5, .01), (1e5, .001))))
CONST = {}
for k, v in dict(B=64, Bp=32, m=2., m2=5., kap=20., pk=.5, r0=.01, rb=.3, aug=.1, zmin=2., maxpair=20).items():
    for f in (.5, 2): CONST[k, f] = {k: (min(int(v * f), 63) if k == 'Bp' else int(v * f)) if isinstance(v, int) else v * f}


def variants(job):
    kind, name, fold = job; out = f'{OUT}/{kind}__{name}__{fold}.pkl'
    if os.path.exists(out): return
    z = np.load(f'{SPLITS}/{name}__{fold}.npz'); R = {}
    for k, kw in (ABLATION if kind == 'ablation' else CONST).items():
        t = time.time(); m = EVIDA(**kw).fit(z['Xa'], z['ya'], int(z['K'])); t = time.time() - t
        R[k] = {q: (logloss(P, z['yb']), auc(P, z['yb'])) for q in (('0', 'mcar3', 'mcar6', 'mar3') if kind == 'ablation' else ('0',)) for P in [m.predict_proba(z['q_' + q])]}; R[k]['time'] = t
    save(R, out)


if __name__ == '__main__':
    from joblib import Parallel, delayed
    names = sorted({os.path.basename(f).rsplit('__', 1)[0] for f in glob.glob(SPLITS + '/*__0.npz')})
    for w in sys.argv[1:]:
        t = time.time()
        if w == 'copies': f, J = copies, names
        elif w == 'simulation': f, J = simulation, [(k, r, n, i) for i in range(30) for n in (200, 1000) for k, r in (('shared', 0.), ('shared', .3), ('shared', .6), ('shared', .9), ('stress', 0.))]
        elif w.startswith('ablation'):             # 'ablation0': first outer fold only; 'ablation': all folds, first folds first
            f, J = variants, sorted((('ablation', os.path.basename(x)[:-4].rsplit('__', 1)[0], int(x[:-4].rsplit('__', 1)[1])) for x in glob.glob(SPLITS + '/*.npz')), key=lambda j: (j[2], j[1]))
            if w == 'ablation0': J = [j for j in J if j[2] == 0]
        else: f, J = variants, [('constants', d, 0) for d in names]
        Parallel(n_jobs=2, batch_size=1)(delayed(f)(j) for j in J); print(w, len(J), 'jobs', round((time.time() - t) / 60, 1), 'min', flush=True)

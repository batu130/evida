"""Added during internal review of the EVIDA paper.
1. matched: weighted naive Bayes on EVIDA's own evidence tables (no sharing, no learned correction, no pairs; only the weights u are learned, by the same criterion)
   and the same model with the sharing rule. First outer fold of the 110 data sets.
2. pairs: how often two findings that point the same way give a smaller total than the stronger one alone; in data and in simulated patients whose truth is known.
python review_experiments.py matched|pairs|pairsim
"""
import os, sys, glob, pickle, time
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v] = '1'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from paper_experiments import EVIDA, SPLITS, ROOT, auc, logit, logloss, save, truth, world
OUT = ROOT + '/makale/rev'; os.makedirs(OUT, exist_ok=True)
ONLYU = ((1e5, 10.), (1e5, 1.), (1e5, .1), (1e5, .01), (1e5, .001))
VAR = dict(weights_only=dict(share=False, pairs=False, LAM=ONLYU), weights_and_sharing=dict(share=True, pairs=False, LAM=ONLYU))


def matched(name):
    out = f'{OUT}/matched__{name}.pkl'
    if os.path.exists(out): return
    z = np.load(f'{SPLITS}/{name}__0.npz'); R = {}
    for k, kw in VAR.items():
        m = EVIDA(**kw).fit(z['Xa'], z['ya'], int(z['K'])); R[k] = {}
        for q in ('0', 'mcar3', 'mcar6', 'mar3'): P = m.predict_proba(z['q_' + q]); R[k][q] = (logloss(P, z['yb']), auc(P, z['yb']))
    save(R, out)


def pair_scores(m, X, I, J):
    """scores (log odds minus baseline) of finding i alone, j alone and both, for every row of X and every listed pair"""
    l0 = m.lp[1] - m.lp[0]; p = X.shape[1]; A = np.full((len(X), p), np.nan)
    for j in range(p): Z = np.full_like(X, np.nan); Z[:, j] = X[:, j]; A[:, j] = logit(m.predict_proba(Z)) - l0
    B = np.zeros((len(X), len(I)))
    for c, (i, j) in enumerate(zip(I, J)): Z = np.full_like(X, np.nan); Z[:, [i, j]] = X[:, [i, j]]; B[:, c] = logit(m.predict_proba(Z)) - l0
    return A, B


def pairs(name):
    out = f'{OUT}/pairs__{name}.pkl'
    if os.path.exists(out): return
    z = np.load(f'{SPLITS}/{name}__0.npz')
    if int(z['K']) != 2: return
    X, Q = z['Xa'], z['q_0']; r = np.random.default_rng(0); Q = Q[r.permutation(len(Q))[:100]]; m = EVIDA().fit(X, z['ya'], 2)
    I, J = np.triu_indices(X.shape[1], 1); k = r.permutation(len(I))[:100]; I, J = I[k], J[k]; A, B = pair_scores(m, Q, I, J)
    ok = ~np.isnan(Q[:, I]) & ~np.isnan(Q[:, J]); a, b = np.where(ok, A[:, I], 0), np.where(ok, A[:, J], 0)
    save(dict(a=a, b=b, ab=B, ok=ok, M=np.maximum(m.M[I, J], m.M[J, I])), out)


def pairsim(job):
    rho, n, rep = job; out = f'{OUT}/pairsim__{rho}_{n}_{rep}.pkl'
    if os.path.exists(out): return
    from scipy.stats import multivariate_normal as mvn
    r = np.random.default_rng([7, int(100 * rho), n, rep]); d, S0, S1 = world('shared', rho, r)
    def draw(k): y = (r.random(k) < .35).astype(int); return np.where(y[:, None] == 1, r.multivariate_normal(d, S1, k), r.multivariate_normal(np.zeros(8), S0, k)), y
    X, y = draw(n); Q, _ = draw(500); m = EVIDA().fit(X, y, 2); I, J = np.triu_indices(4, 1); A, B = pair_scores(m, Q, I, J); one, _ = truth(Q, d, S0, S1)
    T = np.column_stack([mvn(d[[i, j]], S1[np.ix_([i, j], [i, j])]).logpdf(Q[:, [i, j]]) - mvn(np.zeros(2), S0[np.ix_([i, j], [i, j])]).logpdf(Q[:, [i, j]]) for i, j in zip(I, J)])
    save(dict(a=A[:, I], b=A[:, J], ab=B, ta=one[:, I], tb=one[:, J], tab=T), out)


if __name__ == '__main__':
    from joblib import Parallel, delayed
    names = sorted({os.path.basename(f).rsplit('__', 1)[0] for f in glob.glob(SPLITS + '/*__0.npz')})
    for w in sys.argv[1:]:
        t = time.time(); f, L = dict(matched=(matched, names), pairs=(pairs, names), pairsim=(pairsim, [(rho, n, i) for i in range(20) for n in (200, 1000) for rho in (.3, .6)]))[w]
        Parallel(n_jobs=2, batch_size=1)(delayed(f)(j) for j in L); print(w, len(L), round((time.time() - t) / 60, 1), 'min', flush=True)

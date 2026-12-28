"""Scores and registered tests of the blind test.

    python analyse.py results                  # reads the .npz files, writes scores.csv and the tables
    python analyse.py --scores scores.csv      # repeats the tests from the scores alone
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

COMPLETE, INCOMPLETE = "complete", ["random30", "random60", "conditional30"]
MARGIN, FLOOR = 0.015, 0.001  # registered margin; mean losses below the floor are set to it, so that ratios stay finite
TUNED = ["Logistic regression", "GAM", "Random forest", "XGBoost", "LightGBM", "CatBoost", "EBM", "FlagGAM", "Weighted naive Bayes", "NeuMiss", "RealMLP"]
TWO_CLASS, PRETRAINED = ["M-GAM", "DNAMite"], ["TabICL", "TabPFN 3.5"]
ORDERS = ["EVIDA order 1", "EVIDA order 2", "EVIDA order 6"]
KNOWN = ["gallstone_disease", "regensburg_pediatric_appendicitis"]  # sets that the author had used with other methods
KEY = ["dataset", "repeat", "fold", "situation"]


def score(P, y):
    P = np.asarray(P, float)
    P = np.clip(P / P.sum(1, keepdims=True), 1e-6, 1)
    K, n = P.shape[1], len(y)
    seen = [k for k in range(K) if 0 < (y == k).sum() < n]
    auc = np.mean([roc_auc_score(y == k, P[:, k]) for k in (seen if K > 2 else [1])]) if seen else np.nan
    out = dict(log_loss=-np.log(P[np.arange(n), y]).mean(), auc=auc, brier=((P - np.eye(K)[y]) ** 2).sum(1).mean(), accuracy=(P.argmax(1) == y).mean())
    if K == 2 and 0 < y.sum() < n:  # calibration slope: logistic regression of the class on the log odds
        x = np.log(P[:, 1] / P[:, 0])
        f = lambda b: np.logaddexp(0, -(2 * y - 1) * (b[0] + b[1] * x)).sum()
        out["slope"] = minimize(f, [0.0, 1.0]).x[1]
    return out


def collect(folder):
    rows = []
    for f in sorted(Path(folder).glob("**/*.npz")):
        z = np.load(f)
        info, y = json.loads(str(z["info"])), z["y"].astype(int)
        for s in [COMPLETE] + INCOMPLETE:
            rows.append(dict({k: info[k] for k in ("method", "dataset", "repeat", "fold", "n_train", "p", "seconds")}, K=z[s].shape[1], situation=s, **score(z[s], y)))
    return pd.DataFrame(rows)


def holm(p):
    p, h, top = np.asarray(p, float), np.empty(len(p)), 0
    for i, j in enumerate(np.argsort(p)):
        top = max(top, min(1, p[j] * (len(p) - i)))
        h[j] = top
    return h


def hodges_lehmann(d):
    """Median of the Walsh averages with the 95% interval that inverts the signed-rank test."""
    n = len(d)
    w = np.sort(((d[:, None] + d[None]) / 2)[np.triu_indices(n)])
    k = max(int(np.floor(n * (n + 1) / 4 - 1.96 * np.sqrt(n * (n + 1) * (2 * n + 1) / 24))), 1)
    return np.median(w), w[k - 1], w[len(w) - k]


def pairs(S, rival, situations, measure="log_loss", sets=None):
    """Mean score of EVIDA and of the rival per data set, over the folds that both have finished in all the situations."""
    S = S[S.situation.isin(situations)]
    if sets is not None:
        S = S[S.dataset.isin(sets)]
    M = pd.concat([S[S.method == m].set_index(KEY)[measure].rename(m) for m in ("EVIDA", rival)], axis=1).dropna()
    full = M.groupby(level=[0, 1, 2]).size() == len(situations)
    M = M[full.reindex(M.index.droplevel(3)).to_numpy()]
    return M.groupby(level=0).mean()


def ratio(M):
    return np.log(np.maximum(M.iloc[:, 0], FLOOR) / np.maximum(M.iloc[:, 1], FLOOR)).to_numpy()


def folds_done(S):
    """Folds of every rival on the sets that it is meant for, against those of EVIDA."""
    S = S[S.situation == COMPLETE]
    rows = []
    for r in TUNED + TWO_CLASS + PRETRAINED:
        meant = S[S.K == 2] if r in TWO_CLASS else S
        rows.append(dict(method=r, folds=int((meant.method == "EVIDA").sum()), done=int((meant.method == r).sum())))
    return pd.DataFrame(rows)


def filled(S, rival):
    """Scores in which the missing folds of a rival are replaced by those of random forest."""
    meant = S[S.K == 2] if rival in TWO_CLASS else S
    gaps = meant[meant.method == "EVIDA"].set_index(KEY).index.difference(meant[meant.method == rival].set_index(KEY).index)
    spare = meant[meant.method == "Random forest"].set_index(KEY)
    return pd.concat([S, spare[spare.index.isin(gaps)].reset_index().assign(method=rival)], ignore_index=True)


def table(S, rivals, situations, margin=None, sets=None):
    rows = []
    for r in rivals:
        M = pairs(S, r, situations, sets=sets)
        if len(M) < 6:
            continue
        d = ratio(M)
        e, a, b = (100 * (np.exp(v) - 1) for v in hodges_lehmann(d))
        p = wilcoxon(d - np.log(1 + margin), alternative="less").pvalue if margin else wilcoxon(d).pvalue
        rows.append(dict(rival=r, sets=len(M), evida=M.iloc[:, 0].mean(), rival_mean=M.iloc[:, 1].mean(), better=int((d < 0).sum()), worse=int((d > 0).sum()), difference=e, low=a, high=b, p=p))
    T = pd.DataFrame(rows)
    if len(T):
        T["holm"] = holm(T.p)
    return T


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    q.add_argument("folder", nargs="?")
    q.add_argument("--scores")
    q.add_argument("--out", default="tables")
    q = q.parse_args()
    S = pd.read_csv(q.scores) if q.scores else collect(q.folder)
    out = Path(q.out)
    out.mkdir(parents=True, exist_ok=True)
    if not q.scores:
        S.round(6).to_csv(out / "scores.csv", index=False)
    kind = pd.read_csv(Path(__file__).parent / "datasets.csv", index_col="name").domain
    clinical = kind.index[kind == "medical & healthcare"]
    result = {
        "A primary: complete data, not worse by the margin": table(S, TUNED, [COMPLETE], MARGIN),
        "B primary: incomplete persons, mean of the three situations": table(S, TUNED, INCOMPLETE),
        "A without the two sets known to the author": table(S[~S.dataset.isin(KNOWN)], TUNED, [COMPLETE], MARGIN),
        "B without the two sets known to the author": table(S[~S.dataset.isin(KNOWN)], TUNED, INCOMPLETE),
        "complete data, difference": table(S, TUNED + TWO_CLASS + PRETRAINED + ORDERS, [COMPLETE]),
        "incomplete persons, difference": table(S, TWO_CLASS + PRETRAINED + ORDERS, INCOMPLETE),
        "clinical sets, complete data": table(S, TUNED + PRETRAINED, [COMPLETE], sets=clinical),
        "clinical sets, incomplete persons": table(S, TUNED + PRETRAINED, INCOMPLETE, sets=clinical),
    }
    for s in INCOMPLETE:
        result[f"{s} alone"] = table(S, TUNED + TWO_CLASS + PRETRAINED, [s])
    result["folds"] = count = folds_done(S)
    for r in count.method[(count.done > 0) & (count.done < 0.95 * count.folds)]:
        F = filled(S, r)
        result[f"{r} with random forest in its missing folds, complete"] = table(F, [r], [COMPLETE], MARGIN if r in TUNED else None)
        result[f"{r} with random forest in its missing folds, incomplete"] = table(F, [r], INCOMPLETE)
    pd.set_option("display.width", 200)
    for i, (name, T) in enumerate(result.items()):
        T.to_csv(out / f"{i + 1:02d} {name.replace(':', '')}.csv".replace(" ", "_"), index=False)
        print(f"\n=== {name}\n{T.round(4).to_string(index=False)}")
    mean = S.groupby(["method", "situation", "dataset"])[["log_loss", "auc", "brier", "accuracy", "slope"]].mean().groupby(level=[0, 1]).agg(["mean", "median", "count"])
    mean.columns = ["_".join(c) for c in mean.columns]
    mean.round(5).to_csv(out / "means.csv")

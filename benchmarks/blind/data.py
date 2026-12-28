"""Data sets of the blind test: download, cleaning, folds and masks. Nothing here depends on a method."""
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

HERE = Path(__file__).resolve().parent
REPO, REVISION = "TabArena/BeyondArena", "2ecfe882ccfb814fc27c4de10a64ceefd5d7655c"  # data published with BeyondArena
MAX_ROWS = 3750  # five folds leave 3,000 training rows
SITUATIONS = ("complete", "random30", "random60", "conditional30")


def listed():
    return pd.read_csv(HERE / "datasets.csv", index_col="name")


def _uuid(name):
    for f in ("datasets.csv", "used.csv"):  # used.csv: sets of the suite that had been used before, for checks of the programs
        T = pd.read_csv(HERE / f, index_col="name")
        if name in T.index:
            return T.loc[name, "uuid"]
    raise KeyError(name)


def _file(path):
    from huggingface_hub import hf_hub_download

    return hf_hub_download(REPO, path, repo_type="dataset", revision=REVISION)


def load(name):
    """Table X (numbers as float, names as category) and class codes y."""
    if name.startswith("demo"):
        return demo(name)
    folder = f"{name}/{_uuid(name)}"
    types = json.loads(Path(_file(f"{folder}/dtypes.json")).read_text())
    target = json.loads(Path(_file(f"{folder}/task_metadata.predictive-ml-task-mold-v1.json")).read_text())["target_column_name"]
    return clean(pd.read_parquet(_file(f"{folder}/dataset.parquet")), types, target)


def clean(D, types, target):
    """Drop free text and dates, draw at most MAX_ROWS rows (stratified), drop columns without variation."""
    D = D[D[target].notna()].reset_index(drop=True)
    labels, y = np.unique(D[target].astype(str), return_inverse=True)
    if len(D) > MAX_ROWS:
        i = np.sort(train_test_split(np.arange(len(D)), train_size=MAX_ROWS, stratify=y, random_state=2026)[0])
        D, y = D.iloc[i].reset_index(drop=True), y[i]
    X = {}
    for c in D.columns:
        t = str(types.get(c, D[c].dtype))
        if c == target or t.startswith(("string", "datetime", "object")):
            continue
        v = D[c]
        if t.startswith("category"):
            v = pd.Series(pd.Categorical(v.astype(object).where(v.notna(), None).map(lambda s: None if s is None else str(s))))
        else:
            v = pd.to_numeric(v, errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
        if v.nunique() > 1:
            X[str(c)] = v
    return pd.DataFrame(X), y


def demo(name):
    """A small table made from scikit-learn data, used to test the programs without touching the blind sets."""
    from sklearn.datasets import load_breast_cancer, load_wine

    D = load_wine(as_frame=True) if "3" in name else load_breast_cancer(as_frame=True)
    X, y, r = D.data.iloc[:, :8].astype(float).copy(), D.target.to_numpy(), np.random.default_rng(0)
    X["place"] = pd.Categorical(np.where(r.random(len(y)) < 0.4, np.array(["a", "b", "c"])[y], r.choice(list("abcd"), len(y))))
    X["side"] = pd.Categorical(r.choice(["left", "right"], len(y)))
    X.columns = [str(c).replace("/", " ") for c in X.columns]
    return X.mask(r.random(X.shape) < 0.05), y


def folds(y):
    """Stratified five-fold split, three times for sets with fewer than 1,000 rows. Yields repeat, fold, training and test rows."""
    for r in range(3 if len(y) < 1000 else 1):
        for f, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=77 + r).split(np.zeros(len(y)), y)):
            yield r, f, a, b


def hide_at_random(known, share, rng):
    """Every value is hidden independently; a row that would lose all its known values keeps one."""
    keep = rng.random(known.shape) >= share
    for i in np.flatnonzero(~(known & keep).any(1) & known.any(1)):
        keep[i, rng.choice(np.flatnonzero(known[i]))] = True
    return keep


def hide_by_driver(X, share, rng):
    """One feature, drawn at random, stays visible; the probability of being hidden rises with the rank of the row on it."""
    j = rng.integers(X.shape[1])
    v = X.iloc[:, j]
    v = v.cat.codes.where(v.notna()).astype(float) if isinstance(v.dtype, pd.CategoricalDtype) else v
    v = v.fillna(v.median()).to_numpy()
    rank = np.argsort(np.argsort(v + 1e-9 * (np.ptp(v) + 1) * rng.random(len(v)))) / len(v)
    keep = rng.random(X.shape) >= np.clip(2 * share * rank, 0, 0.95)[:, None]
    keep[:, j] = True
    return keep


def fold_data(X, y, name, repeat, fold, a, b):
    """Training table, test tables of the four situations and the masked copies with which the rivals are retrained."""
    seed = [2026, zlib.crc32(name.encode()), repeat, fold]
    r, s = np.random.default_rng(seed + [0]), np.random.default_rng(seed + [1])
    Xa, Xb = X.iloc[a].reset_index(drop=True), X.iloc[b].reset_index(drop=True)
    known = Xb.notna().to_numpy()
    test = dict(complete=Xb, random30=Xb.where(hide_at_random(known, 0.3, r)), random60=Xb.where(hide_at_random(known, 0.6, r)))
    test["conditional30"] = Xb.where(hide_by_driver(Xb, 0.3, r))
    known = Xa.notna().to_numpy()
    copies = pd.concat([Xa, Xa.where(hide_at_random(known, 0.3, s)), Xa.where(hide_at_random(known, 0.6, s))], ignore_index=True)
    return dict(X=Xa, y=y[a], copies=copies, test=test, y_test=y[b], K=int(y.max()) + 1)


if __name__ == "__main__":  # loading check: sizes only, no method is run
    for name in listed().index:
        try:
            X, y = load(name)
            print(name, "rows", len(X), "features", X.shape[1], "nominal", sum(isinstance(t, pd.CategoricalDtype) for t in X.dtypes), "classes", int(y.max()) + 1, "missing %.3f" % X.isna().mean().mean(), flush=True)
        except Exception as e:
            print("FAILED", name, repr(e)[:300], flush=True)

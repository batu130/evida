"""The rivals and their settings. Every rival gets the data in the form that it handles best:

* ``matrix``: numbers, nominal features as 0/1 columns (:class:`evida.Indicators`, levels from the training rows), NaN = missing;
* ``frame`` : a DataFrame whose nominal columns are of dtype category, for methods with their own treatment of them.
"""
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer, StandardScaler

from closest import WeightedNB, flaggam, mgam
from evida import EVIDA, Indicators
from evida._model import EVIDA as Core
from protocol import all_classes, grid, held_out, inner_folds, log_loss, rows, temperature, tempered, tune

warnings.filterwarnings("ignore")
nominal = lambda X: [c for c in X.columns if isinstance(X[c].dtype, pd.CategoricalDtype)]


# ---------------------------------------------------------------- linear models
class Filled:
    """Iterative regression imputation (ten rounds of Bayesian ridge regression, limited to the observed range) with one
    missingness column per incomplete feature. Integer columns with 3 to 10 levels are rounded to the nearest level."""

    memory = {}  # the imputer of a training part is learned once and used by all settings

    @classmethod
    def of(cls, X):
        key = X.shape, hash(X.tobytes())
        if key not in cls.memory:
            if len(cls.memory) > 8:
                cls.memory.clear()
            cls.memory[key] = cls(X)
        return cls.memory[key]

    def __init__(self, X):
        self.gaps = np.isnan(X).any(0)
        self.middle = np.nan_to_num(np.nanmedian(X, 0))
        levels = [np.unique(c[~np.isnan(c)]) for c in X.T]
        self.levels = [u if 2 < len(u) <= 10 and np.all(u == np.round(u)) else None for u in levels]
        self.model = None
        if self.gaps.any():
            low, high = np.array([u.min() if len(u) else 0.0 for u in levels]), np.array([u.max() if len(u) else 1.0 for u in levels])
            near = 50 if X.shape[1] > 100 else None
            self.model = IterativeImputer(max_iter=10, random_state=0, initial_strategy="median", keep_empty_features=True, min_value=low, max_value=np.where(high <= low, low + 1e-6, high), n_nearest_features=near).fit(X)

    def transform(self, X):
        N = np.isnan(X)
        Z = self.model.transform(X) if self.model is not None else np.where(N, self.middle, X)
        for j, u in enumerate(self.levels):
            if u is not None and N[:, j].any():
                Z[N[:, j], j] = u[np.abs(Z[N[:, j], j][:, None] - u[None]).argmin(1)]
        return Z, N[:, self.gaps].astype(float)


class Linear:
    """Ridge logistic regression; with ``knots`` a GAM: cubic splines for every column with more than two values."""

    def __init__(self, K, copies, C, knots=None):
        self.C, self.knots = C, knots

    def _design(self, X, fit=False):
        Z, N = self.fill.transform(X)
        if self.knots is None:
            parts = [Z[:, [j]] if u is None else (Z[:, [j]] == u[None]).astype(float) for j, u in enumerate(self.fill.levels)]
            return np.column_stack(parts + [N])
        if fit:
            self.smooth = np.array([len(np.unique(c)) > 2 for c in Z.T])
            self.spline = SplineTransformer(n_knots=self.knots, degree=3, knots="quantile").fit(Z[:, self.smooth]) if self.smooth.any() else None
        return np.hstack(([self.spline.transform(Z[:, self.smooth])] if self.spline is not None else []) + [Z[:, ~self.smooth], N])

    def fit(self, X, y):
        self.fill = Filled.of(X)
        A = self._design(X, True)
        self.scale = StandardScaler().fit(A)
        self.model = LogisticRegression(C=self.C, max_iter=400).fit(self.scale.transform(A), y)
        self.classes_ = self.model.classes_
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(self.scale.transform(self._design(X)))


# ---------------------------------------------------------------- trees
def forest(K, copies, **a):
    return RandomForestClassifier(300, random_state=0, n_jobs=1, **a)


def xgboost(K, copies, **a):
    from xgboost import XGBClassifier

    return XGBClassifier(n_jobs=1, verbosity=0, tree_method="hist", subsample=0.8, colsample_bytree=0.8, enable_categorical=True, random_state=0, **a)


def lightgbm(K, copies, **a):
    from lightgbm import LGBMClassifier

    return LGBMClassifier(n_jobs=1, verbose=-1, random_state=0, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, **a)


class CatBoost:
    def __init__(self, K, copies, **a):
        from catboost import CatBoostClassifier

        self.model = CatBoostClassifier(verbose=0, thread_count=1, random_seed=0, allow_writing_files=False, loss_function="MultiClass" if K > 2 else "Logloss", **a)

    @staticmethod
    def _names(X):
        return X.assign(**{c: X[c].astype(object).where(X[c].notna(), "missing").astype(str) for c in nominal(X)})

    def fit(self, X, y):
        self.model.fit(self._names(X), y, cat_features=nominal(X))
        self.classes_ = self.model.classes_
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(self._names(X))


def ebm(X, y, K, copies, test, owner=None):
    """Explainable boosting machine with the capacity recommended by its developers. Interactions (none or 3 per feature) are
    chosen with a lighter model; out-of-fold predictions, temperature and final model use the full capacity."""
    from interpret.glassbox import ExplainableBoostingClassifier

    kinds, names = ["nominal" if c in nominal(X) else "continuous" for c in X.columns], list(X.columns)
    table = lambda Q: Q.assign(**{c: Q[c].astype(object).where(Q[c].notna(), None) for c in nominal(Q)})
    fold, use = inner_folds(y, copies)
    light = dict(outer_bags=4, learning_rate=0.04, max_rounds=4000)

    def make(pairs, a, keep):
        more = {}
        if copies > 1:  # validation inside the EBM by row, not by copy
            i = np.flatnonzero(keep)
            more = dict(bags=np.array([np.where(held_out(y, copies, s)[i], -1, 1) for s in range(a.get("outer_bags", 14))], dtype=np.int8).T)
        return ExplainableBoostingClassifier(feature_names=names, feature_types=kinds, random_state=0, n_jobs=int(os.environ.get("EBM_CORES", 1)), interactions=pairs, **a).fit(table(rows(X, keep)), y[keep], **more)

    def out_of_fold(pairs, a):
        O = np.full((len(y), K), 1e-6)
        for i in range(3):
            m = make(pairs, a, fold != i)
            O[fold == i] = all_classes(m, m.predict_proba(table(rows(X, fold == i))), K)
        return O

    pairs = min((0, "3x"), key=lambda v: log_loss(out_of_fold(v, light)[use], y[use]))
    O = out_of_fold(pairs, {})
    t, m = temperature(O[use], y[use]), make(pairs, {}, np.ones(len(y), bool))
    return {k: tempered(all_classes(m, m.predict_proba(table(Q)), K), t) for k, Q in test.items()}, dict(interactions=pairs, temperature=t)


# ---------------------------------------------------------------- neural networks
class NeuralTable:
    """Numbers with the median for missing values and 0/1 columns that mark them; names with a level for missing."""

    def _table(self, X, fit=False):
        cat = nominal(X)
        num = [c for c in X.columns if c not in cat]
        if fit:
            self.middle, self.gaps = X[num].median().fillna(0), [c for c in num if X[c].isna().any()]
        Z = X[num].fillna(self.middle).astype(np.float32)
        Z = Z.assign(**{f"{c} missing": X[c].isna().astype(np.float32) for c in self.gaps})
        return Z.assign(**{c: X[c].astype(object).where(X[c].notna(), "missing").astype(str) for c in cat}), cat


class RealMLP(NeuralTable):
    """RealMLP (Holzmüller et al., NeurIPS 2024): tuned defaults (setting 0) or a draw from the authors' search space, without
    label smoothing, best epoch by cross-entropy on held-out rows."""

    def __init__(self, K, copies, setting, starts=1):
        self.copies, self.starts, self.setting = copies, starts, setting

    def fit(self, X, y):
        import torch

        if not hasattr(torch.jit, "script"):  # removed from recent versions of torch; pytabkit uses it only for speed
            torch.jit.script = lambda f: f
        from pytabkit.models.alg_interfaces.nn_interfaces import RealMLPParamSampler
        from pytabkit.models.sklearn.sklearn_interfaces import RealMLP_TD_Classifier

        torch.set_num_threads(1)
        a = {} if self.setting == 0 else RealMLPParamSampler(is_classification=True).sample_params(self.setting)
        a = {k: v for k, v in a.items() if k not in ("ls_eps", "use_ls")}
        Z, cat = self._table(X, True)
        out = np.stack([np.flatnonzero(held_out(y, self.copies, s)) for s in range(self.starts)])
        self.model = RealMLP_TD_Classifier(device="cpu", random_state=0, n_cv=self.starts, n_refit=0, n_threads=1, val_metric_name="cross_entropy", use_ls=False, **a)
        self.model.fit(Z, y, val_idxs=out, cat_col_names=cat)
        self.classes_ = self.model.classes_
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(self._table(X)[0])


def neumiss(K, copies, **a):
    import torch
    from neumiss import NeuMiss

    torch.set_num_threads(1)
    return NeuMiss(K, copies, **a)


class Writable(pd.DataFrame):
    """DNAMite 1.0.8 writes into DataFrame.values, which is read-only from pandas 3 on."""

    @property
    def _constructor(self):
        return Writable

    @property
    def values(self):
        return super().values.copy()


class DNAMite:
    """DNAMite (Van Ness and Udell), a neural additive model with a bin of its own for missing values; two classes.

    Without pairs of features, which multiply its time by about ten."""

    def __init__(self, K, copies, learning_rate, starts=1):
        if K != 2:
            raise ValueError("the classifier of DNAMite handles two classes")
        self.copies, self.a = copies, dict(learning_rate=learning_rate, n_val_splits=starts, random_state=0)

    @staticmethod
    def _names(X):
        return Writable(X.assign(**{c: X[c].astype(object).where(X[c].notna(), np.nan) for c in nominal(X)}))

    def fit(self, X, y):
        import dnamite.models.base_model as base
        import torch
        from dnamite.models import DNAMiteBinaryClassifier

        torch.set_num_threads(1)

        def by_row(D, t, test_size, random_state):  # validation by row, not by copy
            v = held_out(np.asarray(t), self.copies, random_state, test_size)
            return D[~v], D[v], t[~v], t[v]

        base.train_test_split = by_row
        self.model = DNAMiteBinaryClassifier(**self.a)
        self.model.fit(self._names(X), y)
        return self

    def predict_proba(self, X):
        P = np.asarray(self.model.predict_proba(self._names(X)), float)
        return P if P.ndim == 2 else np.c_[1 - P, P]


# ---------------------------------------------------------------- pretrained models
def one_version_per_row(copies_table, n, seed=0):
    """Context for incomplete persons: every training row once, a random third each as published, with 30% and 60% hidden."""
    v = np.random.default_rng(seed).permutation(np.arange(n) % 3)
    return rows(copies_table, np.arange(n) + n * v)


def pretrained(make):
    def run(D):
        n, P = len(D["y"]), {}
        for table, names in ((D["X"], ["complete"]), (one_version_per_row(D["copies"], n), ["random30", "random60", "conditional30"])):
            m = make(table).fit(table, D["y"])  # the test tables of one context are predicted in one call, which saves time
            Q = all_classes(m, m.predict_proba(pd.concat([D["test"][k] for k in names], ignore_index=True)), D["K"])
            P.update(dict(zip(names, np.split(Q, len(names)))))
        return P, {}

    return run


def tabicl(table):
    from tabicl import TabICLClassifier

    # wide tables: one member of the ensemble at a time, which saves memory and leaves the predictions as they are
    return TabICLClassifier(device="cpu", random_state=0, n_jobs=int(os.environ.get("CORES", 4)), batch_size=1 if table.size > 200_000 else 8)


class TabPFN:
    """TabPFN 3.5 with its released main weights; nominal columns as codes that are declared as categorical."""

    def __init__(self, table):
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion

        where = [i for i, c in enumerate(table.columns) if c in nominal(table)]
        self.model = TabPFNClassifier.create_default_for_version(ModelVersion.V3_5, device="cpu", model_path=os.environ["TABPFN_WEIGHTS"], ignore_pretraining_limits=True, random_state=0, categorical_features_indices=where or None)

    @staticmethod
    def _codes(X):
        return X.assign(**{c: X[c].cat.codes.where(X[c].notna()).astype(float) for c in nominal(X)}).to_numpy(float)

    def fit(self, X, y):
        self.model.fit(self._codes(X), y)
        self.classes_ = self.model.classes_
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(self._codes(X))


# ---------------------------------------------------------------- EVIDA and the higher orders of its sharing rule
class HigherOrder(Core):
    """The series of Theorem 1 cut after ``order`` further terms: a <- b + (I - P) a with b = 1 / n(S). Order 0 is EVIDA."""

    order = 1

    def wt(self, known, pairs, M=None):
        w, wd = Core.wt(self, known, pairs, M)
        M, A = (self.M if M is None else M).astype(float), w > 0
        n, b = np.where(A, 1 / np.where(A, w, 1), 1.0), w.astype(float)
        a = b.copy()
        for _ in range(self.order):
            a = b + a - A * ((a @ M) / n)
        a = np.where(A & (np.abs(a) < 1e-6), 1e-6, a)
        return np.ascontiguousarray(a.astype(np.float32)), wd


def evida(D):
    from evida import BACKEND

    m = EVIDA().fit(D["X"], D["y"])
    return {k: m.predict_proba(Q) for k, Q in D["test"].items()}, dict(pairs=len(m.core_.pr), backend=BACKEND)


def higher_order(order):
    def run(D):
        e = Indicators().fit(D["X"])
        X = e.transform(D["X"])
        use = [j for j in range(X.shape[1]) if len(np.unique(X[~np.isnan(X[:, j]), j])) > 1]
        m = HigherOrder()
        m.order = order
        m.fit(X[:, use], D["y"], D["K"])
        return {k: m.predict_proba(e.transform(Q)[:, use]) for k, Q in D["test"].items()}, {}

    return run


# ---------------------------------------------------------------- how a rival is run on one fold
def retrained(fit, matrix):
    """Fit twice: on the training rows for complete persons, and on the rows plus their masked copies for incomplete ones."""

    def run(D):
        change = (lambda T: T)
        owner = None
        if matrix:
            e = Indicators().fit(D["X"])
            change, owner = e.transform, np.repeat(np.arange(len(e.groups_)), [len(g) for g in e.groups_])
        P, info = {}, {}
        for table, copies, names in ((D["X"], 1, ["complete"]), (D["copies"], 3, ["random30", "random60", "conditional30"])):
            q, a = fit(change(table), np.tile(D["y"], copies), D["K"], copies, {k: change(D["test"][k]) for k in names}, owner)
            P.update(q)
            info["complete" if copies == 1 else "incomplete"] = a
        return P, info

    return run


def tuned(make, settings, matrix=True, final=None):
    return retrained(lambda X, y, K, copies, test, owner: tune(make, settings, X, y, K, copies, test, final), matrix)


neumiss_settings = [dict(depth=d, layers=l, width=w, lr=r, decay=c) for d, (l, w), r, c in ((d, a, r, c) for d in (3, 10) for a in ((1, 64), (2, 128)) for r, c in ((1e-3, 1e-2), (3e-3, 1e-4)))]
METHODS = {
    "EVIDA": evida,
    "EVIDA order 1": higher_order(1),
    "EVIDA order 2": higher_order(2),
    "EVIDA order 6": higher_order(6),
    "Logistic regression": tuned(Linear, grid(C=[0.001, 0.01, 0.1, 1, 10, 100])),
    "GAM": tuned(Linear, grid(C=[0.001, 0.01, 0.1, 1], knots=[4, 8])),
    "Random forest": tuned(forest, grid(max_features=["sqrt", 0.5], min_samples_leaf=[1, 3, 8])),
    "XGBoost": tuned(xgboost, grid(learning_rate=[0.03, 0.1], max_depth=[2, 4, 6], n_estimators=[60, 200]), matrix=False),
    "LightGBM": tuned(lightgbm, grid(learning_rate=[0.03, 0.1], n_estimators=[60, 200], num_leaves=[4, 15, 31]), matrix=False),
    "CatBoost": tuned(CatBoost, grid(learning_rate=[0.03, 0.1], depth=[2, 4, 6], iterations=[100, 300]), matrix=False),
    "EBM": retrained(ebm, matrix=False),
    "FlagGAM": retrained(flaggam, matrix=True),
    "Weighted naive Bayes": tuned(WeightedNB, grid(bins=[3, 5, 8, 16], ridge=[0.01, 1.0, 10.0, 100.0])),
    "NeuMiss": tuned(neumiss, neumiss_settings, final=dict(starts=5)),
    "RealMLP": tuned(RealMLP, grid(setting=[0, 1, 2, 3, 4, 5]), matrix=False, final=dict(starts=5)),
    "M-GAM": retrained(mgam, matrix=True),
    "DNAMite": tuned(DNAMite, grid(learning_rate=[5e-4, 1e-3, 2e-3, 5e-3]), matrix=False, final=dict(starts=5)),
    "TabICL": pretrained(tabicl),
    "TabPFN 3.5": pretrained(TabPFN),
}
GROUPS = {
    "evida": ["EVIDA", "EVIDA order 1", "EVIDA order 2", "EVIDA order 6"],
    "classic": ["Logistic regression", "GAM", "Random forest", "XGBoost", "LightGBM", "CatBoost", "FlagGAM", "Weighted naive Bayes"],
    "ebm": ["EBM"],
    "neumiss": ["NeuMiss"],
    "realmlp": ["RealMLP"],
    "mgam": ["M-GAM"],
    "dnamite": ["DNAMite"],
    "tabicl": ["TabICL"],
    "tabpfn": ["TabPFN 3.5"],
}

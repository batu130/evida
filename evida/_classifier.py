"""The EVIDA classifier with input checks and explanations that are part of the model."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y, validate_data

from ._encoding import Indicators, is_nominal
from ._model import EVIDA as _Core

POINTS = 10 / np.log(2)  # +10 points double the odds, -10 points halve them
MAX_CLASSES = 64  # fixed array size in the compiled kernels

_TEXT = {
    "en": dict(
        target="Class", base="Probability before anything is known", prob="Probability", feature="Feature", value="Value",
        alone="Probability if only this is known", points="Effect alone", joint="Joint correction", pairs="Two-way effects",
        total="TOTAL", notes="Notes",
        read2="Reading: +10 points double the odds of the class, -10 points halve them.",
        readk="Reading: +10 points double the share of the class relative to the geometric mean of all classes.",
        overlap="These features carry partly the same evidence, which is not counted twice (in brackets: training rows with both known): ",
        both="{a} and {b} ({n})",
        few="{a} and {b} overlap but were seen together in only {n} training rows; the correction may be unreliable.",
        measured="{a} was known in {s:.0f}% of the training rows. The share of this class was {r1:.0f}% where it was known and "
        "{r0:.0f}% where it was not, so its effect includes the effect of having been measured and can mislead where habits "
        "of measurement differ."),
    "tr": dict(
        target="Sınıf", base="Hiçbir bulgu bilinmezken olasılık", prob="Hesaplanan olasılık", feature="Bulgu", value="Değer",
        alone="Yalnız bu bilinseydi olasılık", points="Tek etkisi", joint="Birlikte düzeltme", pairs="İkili etkiler",
        total="TOPLAM", notes="Notlar",
        read2="Okuma: +10 puan olasılık oranını (var / yok) iki katına çıkarır, -10 puan yarıya indirir.",
        readk="Okuma: +10 puan sınıfın payını, bütün sınıfların geometrik ortalamasına göre iki katına çıkarır.",
        overlap="Bu bulgular aynı bilgiyi kısmen paylaşıyor, bilgi ikinci kez sayılmıyor (ayraç içinde: ikisinin birlikte bilindiği eğitim satırı): ",
        both="{a} ve {b} ({n})",
        few="{a} ve {b} örtüşüyor ama birlikte yalnız {n} eğitim satırında görüldü; düzeltme güvenilir olmayabilir.",
        measured="{a} eğitim satırlarının %{s:.0f} kadarında biliniyordu. Bu sınıfın payı bilindiğinde %{r1:.0f}, bilinmediğinde "
        "%{r0:.0f}. Etkisi, ölçülmüş olmanın etkisini de içerir; ölçüm alışkanlığı farklı bir yerde yanıltabilir."),
}


def round_to_sum(a):
    """Round to integers whose sum is the rounded sum, so that the numbers shown add up to the total shown."""
    a = np.asarray(a, float)
    low = np.floor(a).astype(int)
    k = int(np.round(a.sum())) - low.sum()
    if k > 0:
        low[np.argsort(-(a - low), kind="stable")[:k]] += 1
    return low


@dataclass
class Explanation:
    """One prediction, taken apart into the terms of the model.

    The logarithm of the odds of ``target`` (two classes) is that of ``base_probability`` plus ``total_points`` / POINTS,
    and ``total_points`` is the sum of the columns ``effect_alone`` and ``joint_correction`` of ``effects`` and of the
    column ``points`` of ``pairs``. With more classes the points of a class are relative to the mean of all classes, and
    the probability is 2 ** (points / 10) divided by the sum of this quantity over ``class_points``.
    """

    target: object
    base_probability: float
    probability: float
    effects: pd.DataFrame  # feature, value, probability_alone, effect_alone, joint_correction, n_train
    pairs: pd.DataFrame  # feature_1, feature_2, points
    total_points: float
    class_points: pd.Series
    notes: pd.DataFrame  # kind (overlap, few, measured), feature_1, feature_2, n_train, numbers

    def text(self, lang="en"):
        """The explanation as plain text, in English ("en") or Turkish ("tr")."""
        t, e, two = _TEXT[lang], self.effects, len(self.class_points) == 2
        pct = lambda v: f"{100 * v:.1f}%" if lang == "en" else "%" + f"{100 * v:.1f}".replace(".", ",")
        val = lambda v: f"{v:.4g}" if isinstance(v, (float, np.floating)) else str(v)
        i = round_to_sum(np.r_[e.effect_alone, e.joint_correction, self.pairs.points.sum()])
        head = [t["feature"], t["value"], t["alone"], t["points"], t["joint"]]
        rows = [[str(r.feature), val(r.value), pct(r.probability_alone), f"{i[q]:+d}", f"{i[len(e) + q]:+d}"] for q, r in enumerate(e.itertuples())]
        if len(self.pairs):
            rows.append([t["pairs"], "", "", f"{i[-1]:+d}", ""])
        rows.append([t["total"], "", "", f"{i.sum():+d}", ""])
        w = [max(len(r[c]) for r in [head] + rows) for c in range(5)]
        line = lambda r: "  " + r[0].ljust(w[0]) + "".join("  " + r[c].rjust(w[c]) for c in range(1, 5))
        out = [f"{t['target']}: {self.target}", f"{t['base']}: {pct(self.base_probability)}", "", line(head)] + [line(r) for r in rows]
        out += ["", f"{t['prob']}: {pct(self.probability)}", t["read2"] if two else t["readk"]]
        if len(self.notes):
            say = lambda r, key: t[key].format(a=r.feature_1, b=r.feature_2, n=r.n_train, **r.numbers)
            shared = [say(r, "both") for r in self.notes.itertuples() if r.kind == "overlap"]
            out += ["", t["notes"] + ":"] + (["  " + t["overlap"] + "; ".join(shared) + "."] if shared else [])
            out += ["  " + say(r, r.kind) for r in self.notes.itertuples() if r.kind != "overlap"]
        return "\n".join(out)

    __str__ = text


class EVIDA(ClassifierMixin, BaseEstimator):
    """EVIDA classifier. There is nothing to set.

    The score of class k is ``log pi_k + sum over the known features j of [u_j E_jk / n_j(S) + d_jk n_j(S) / n_j(P)]``.
    E is the evidence of a single feature, n_j(S) counts how often it is present among the known features S, and d is a
    learned correction. Missing values are left out of the sum; nothing is imputed.

    X may be an array of numbers or a DataFrame, which may hold nominal columns (dtype object, string or category); they
    are turned into 0/1 columns by :class:`evida.Indicators`. NaN and None are missing values.

    Attributes
    ----------
    classes_ : array of the class labels
    n_features_in_, feature_names_in_ : as in scikit-learn
    """

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags

    # ---------------------------------------------------------------- input
    def _design(self, X, reset):
        """Table -> matrix of numbers with NaN for missing values."""
        numbers = dict(dtype=np.float64, ensure_all_finite="allow-nan")
        frame = isinstance(X, pd.DataFrame)
        if reset:
            self._encoder = Indicators().fit(X) if frame and any(is_nominal(X.iloc[:, j]) for j in range(X.shape[1])) else None
        if self._encoder is None:
            return validate_data(self, X, reset=reset, **numbers)
        validate_data(self, X, reset=reset, skip_check_array=True)
        X = self._encoder.transform(X if frame else pd.DataFrame(X, columns=self._encoder.columns_))
        return check_array(X, estimator=self, **numbers)

    def fit(self, X, y):
        """Fit the model to a table X and the class labels y."""
        Z = self._design(X, reset=True)
        Z, y = check_X_y(Z, y, dtype=np.float64, ensure_all_finite="allow-nan", ensure_min_samples=2, estimator=self)
        check_classification_targets(y)
        self.classes_, code = np.unique(y, return_inverse=True)
        K = len(self.classes_)
        if K < 2:
            raise ValueError("y must hold at least two classes, but it holds one class")
        if K > MAX_CLASSES:
            raise ValueError(f"at most {MAX_CLASSES} classes are supported, but y holds {K} classes")
        self._columns = np.array([j for j, c in enumerate(Z.T) if len(np.unique(c[~np.isnan(c)])) > 1], dtype=int)
        if not len(self._columns):
            raise ValueError("X has no column with two different known values")
        Z = Z[:, self._columns]
        with np.errstate(invalid="ignore", divide="ignore"):
            self.core_ = _Core().fit(Z, code, K)
        # bookkeeping for the explanations: which matrix columns belong to a feature, and how often it was known
        groups = self._encoder.groups_ if self._encoder is not None else [np.array([j]) for j in range(self.n_features_in_)]
        position = {j: i for i, j in enumerate(self._columns)}
        self._groups = [np.array([position[j] for j in g if j in position], dtype=int) for g in groups]
        known = np.column_stack([~np.isnan(Z[:, g[0]]) if len(g) else np.zeros(len(Z), bool) for g in self._groups]).astype(int)
        Y = np.eye(K, dtype=int)[code]
        self._together, self._measured = known.T @ known, np.stack([known.T @ Y, (1 - known).T @ Y])
        b = self.core_.dig(Z, self.core_.c1)
        self._bin_counts = [np.bincount(b[b[:, j] >= 0, j], minlength=len(c) + 1) for j, c in enumerate(self.core_.c1)]
        return self

    # ---------------------------------------------------------------- prediction
    def predict_proba(self, X):
        """Probability of every class for every row of X."""
        check_is_fitted(self)
        return self.core_.predict_proba(self._design(X, reset=False)[:, self._columns])

    def predict(self, X):
        """The most probable class for every row of X."""
        check_is_fitted(self)
        return self.classes_[self.predict_proba(X).argmax(1)]

    # ---------------------------------------------------------------- explanation
    @property
    def _names(self):
        return list(getattr(self, "feature_names_in_", [f"x{j + 1}" for j in range(self.n_features_in_)]))

    def _class_index(self, target):
        if target is None:
            return len(self.classes_) - 1
        found = np.flatnonzero(self.classes_ == target)
        if not len(found):
            raise ValueError(f"{target!r} is not one of the classes {list(self.classes_)}")
        return int(found[0])

    def _terms(self, Z):
        """The terms of the score, rows x (features, then two-way tables) x classes."""
        m = self.core_
        b = m.dig(Z, m.c1)
        known = b >= 0
        cells = [np.where(known, b + m.off[:-1], 0)]
        if m.pr:
            b2 = m.dig(Z, m.c2)
            for (i, j), o in zip(m.pr, m.poff):
                cells.append(np.where((b2[:, i] >= 0) & (b2[:, j] >= 0), o + b2[:, i] * (len(m.c2[j]) + 1) + b2[:, j], 0)[:, None])
        cells = np.hstack(cells)
        w, wd = m.wt(known, m.pr, m.M2 if m.pr else m.M)
        E = np.vstack([m.Ef, m.Fp]) if m.pr else m.Ef
        return (m.u[None, :, None] * w[:, :, None].astype(float) * E[cells] + wd[:, :, None].astype(float) * m.d[cells]) * (w > 0)[:, :, None]

    @staticmethod
    def _points(terms, k):
        """Points of class k: against the other class, or against the mean of all classes when there are more than two."""
        return POINTS * (terms[..., k] - terms[..., 1 - k] if terms.shape[-1] == 2 else terms[..., k] - terms.mean(-1))

    def explain(self, x, target=None):
        """Take the prediction for one row apart.

        x : one row (array, Series or one-row DataFrame)
        target : the class to explain; by default the last one in ``classes_``

        The effect of a feature *alone* is the prediction of this model for a person in whom only this feature is known.
        The *joint correction* is the change of its contribution when the other known features are known as well.
        """
        check_is_fitted(self)
        k, names = self._class_index(target), self._names
        if isinstance(x, pd.Series):
            x = x.to_frame().T
        if not isinstance(x, pd.DataFrame):
            x = np.asarray(x, dtype=object if self._encoder is not None else float)
            x = pd.DataFrame(x.reshape(1, -1), columns=getattr(self, "feature_names_in_", None))
        if len(x) != 1 or x.shape[1] != self.n_features_in_:
            raise ValueError(f"explain needs one row with {self.n_features_in_} values")
        if self._encoder is None and not hasattr(self, "feature_names_in_"):
            x = x.to_numpy(dtype=float)
        z = self._design(x, reset=False)[0, self._columns]
        shown = x.iloc[0].tolist() if isinstance(x, pd.DataFrame) else x[0].tolist()
        use = [j for j, g in enumerate(self._groups) if len(g) and not np.isnan(z[g[0]])]
        Q = np.full((len(use) + 1, len(z)), np.nan)
        for r, j in enumerate(use):
            Q[r, self._groups[j]] = z[self._groups[j]]
        Q[-1] = z
        m, T, P, p = self.core_, self._terms(Q), self.core_.predict_proba(Q), len(z)
        owner = np.empty(p, int)
        for j, g in enumerate(self._groups):
            owner[g] = j
        inside = {j: [p + t for t, (a, b) in enumerate(m.pr) if owner[a] == owner[b] == j] for j in use}
        alone = np.array([self._points(T[r].sum(0), k) for r in range(len(use))])
        joint = np.array([self._points(T[-1][np.r_[self._groups[j], inside[j]].astype(int)].sum(0), k) for j in use])
        effects = pd.DataFrame(dict(
            feature=[names[j] for j in use], value=pd.Series([shown[j] for j in use], dtype=object), probability_alone=P[:-1, k],
            effect_alone=alone, joint_correction=joint - alone, n_train=[int(self._together[j, j]) for j in use]))
        cross = {}
        for t, (a, b) in enumerate(m.pr):
            i, j = sorted((int(owner[a]), int(owner[b])))
            if i != j and i in inside and j in inside:
                cross[i, j] = cross.get((i, j), 0.0) + float(self._points(T[-1][p + t], k))
        pairs = pd.DataFrame([(names[i], names[j], v) for (i, j), v in cross.items()], columns=["feature_1", "feature_2", "points"])
        by_size = lambda s: -s.abs()
        S = m.lp + T[-1].sum(0)
        return Explanation(
            target=self.classes_[k], base_probability=float(m.pi[k]), probability=float(P[-1, k]),
            effects=effects.sort_values("effect_alone", key=by_size, ignore_index=True),
            pairs=pairs.sort_values("points", key=by_size, ignore_index=True),
            total_points=float(joint.sum() + pairs.points.sum()), class_points=pd.Series(POINTS * (S - S.mean()), index=self.classes_),
            notes=self._notes(use, alone, k, names))

    def _notes(self, use, alone, k, names, share=0.2, few=50):
        rows, M = [], self.core_.M
        for a, j in enumerate(use):
            for b, i in enumerate(use[:a]):
                gi, gj = self._groups[i], self._groups[j]
                if max(M[np.ix_(gi, gj)].max(), M[np.ix_(gj, gi)].max()) < share or alone[a] * alone[b] <= 0 or min(abs(alone[a]), abs(alone[b])) < 1.5:
                    continue
                n = int(self._together[i, j])
                rows.append(("few" if n < few else "overlap", names[i], names[j], n, {}))
        for j in use:  # does having been measured carry information about the class?
            (a1, a0), (n1, n0) = self._measured[:, j, k], self._measured[:, j].sum(1)
            if n0 < 0.1 * (n1 + n0) or n0 < 10 or n1 < 10:
                continue
            r1, r0, r = a1 / n1, a0 / n0, (a1 + a0) / (n1 + n0)
            if abs(r1 - r0) < max(0.1, 2.6 * np.sqrt(r * (1 - r) * (1 / n1 + 1 / n0))):
                continue
            rows.append(("measured", names[j], "", int(n1), dict(s=100 * n1 / (n1 + n0), r1=100 * r1, r0=100 * r0)))
        return pd.DataFrame(rows, columns=["kind", "feature_1", "feature_2", "n_train", "numbers"])

    def report(self, x, target=None, lang="en"):
        """The explanation of one row as text, in English ("en") or Turkish ("tr")."""
        return self.explain(x, target).text(lang)

    # ---------------------------------------------------------------- the whole model
    def evidence_table(self, feature, target=None):
        """The effect of every value of one feature when nothing else is known: the table that the model reads."""
        check_is_fitted(self)
        names = self._names
        j = names.index(feature) if feature in names else int(feature)
        k, m, rows = self._class_index(target), self.core_, []
        n_all = (m.M2 if m.pr else m.M).sum(0)  # n_j(P)
        labels = self._encoder.names_ if self._encoder is not None else names
        for c in self._groups[j]:
            cut, o = m.c1[c], slice(m.off[c], m.off[c + 1])
            points = self._points(m.u[c] * m.Ef[o] + m.d[o] / max(n_all[c], 1), k)
            rows.append(pd.DataFrame(dict(column=labels[self._columns[c]], lower=np.r_[-np.inf, cut], upper=np.r_[cut, np.inf], n_train=self._bin_counts[c], effect_alone=points)))
        return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["column", "lower", "upper", "n_train", "effect_alone"])

    def overlap(self):
        """The sharing matrix M: the part of the evidence of the column that the row repeats."""
        check_is_fitted(self)
        labels = self._encoder.names_ if self._encoder is not None else self._names
        labels = [labels[c] for c in self._columns]
        return pd.DataFrame(self.core_.M, index=labels, columns=labels)

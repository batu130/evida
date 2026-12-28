"""Nominal columns as 0/1 columns."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


def is_nominal(column):
    """True for a pandas column whose values are names rather than numbers."""
    t = column.dtype
    return not (pd.api.types.is_numeric_dtype(t) or pd.api.types.is_bool_dtype(t))


class Indicators(TransformerMixin, BaseEstimator):
    """Turn the nominal columns of a DataFrame into 0/1 columns and leave the numeric ones as they are.

    A column with two known levels gives one column, a column with more levels gives one column per level. Levels with
    fewer than ``min_count`` training rows and levels beyond the ``max_levels`` most frequent ones get no column of
    their own: such a value, like a level never seen in training, is 0 in all columns. A missing value is missing in
    all columns of its feature.

    Attributes
    ----------
    names_ : list of str, names of the columns produced
    groups_ : list of int arrays, positions of the columns that belong to each input column
    """

    def __init__(self, max_levels=30, min_count=10):
        self.max_levels = max_levels
        self.min_count = min_count

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.columns_, self.levels_, self.names_, self.groups_ = list(X.columns), [], [], []
        for name in self.columns_:
            start = len(self.names_)
            if not is_nominal(X[name]):
                self.levels_.append(None)
                self.names_.append(str(name))
            else:
                counts = X[name].dropna().astype(str).value_counts()
                order = sorted(counts.index, key=lambda v: (-counts[v], v))
                if len(order) == 2:
                    keep = [max(order)]
                else:
                    keep = [v for v in order[: self.max_levels] if counts[v] >= self.min_count]
                self.levels_.append(keep)
                self.names_ += [f"{name}={v}" for v in keep]
            self.groups_.append(np.arange(start, len(self.names_)))
        return self

    def transform(self, X):
        check_is_fitted(self)
        X = pd.DataFrame(X)
        if list(X.columns) != self.columns_:
            raise ValueError("the columns differ from those seen in fit")
        out = np.empty((len(X), len(self.names_)))
        for name, levels, group in zip(self.columns_, self.levels_, self.groups_):
            if levels is None:
                out[:, group[0]] = pd.to_numeric(X[name], errors="raise").to_numpy(dtype=float, na_value=np.nan)
            else:
                known = X[name].notna().to_numpy()
                text = X[name].astype(object).where(X[name].notna(), None).map(lambda v: None if v is None else str(v))
                for g, v in zip(group, levels):
                    out[:, g] = np.where(known, (text == v).to_numpy(dtype=float), np.nan)
        return out

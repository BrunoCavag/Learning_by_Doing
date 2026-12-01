"""Backend pandas (también se usa internamente para la muestra en el driver)."""
from __future__ import annotations

from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from pandas.util import hash_array

from .. import stats
from .base import Backend, Expr, Namespace

_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_MASK53 = np.uint64((1 << 53) - 1)


def _splitmix64(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        z = x + _GOLDEN
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def hashed_uniform(ids: np.ndarray, seed: int, salt: int) -> np.ndarray:
    """U(0,1) determinista por (id, seed, salt): mismo cliente → mismo ruido."""
    h = hash_array(np.asarray(ids).astype(str).astype(object), categorize=False)
    with np.errstate(over="ignore"):
        key = h ^ (np.uint64(seed) * _GOLDEN) ^ (np.uint64(salt) * np.uint64(0xD1B54A32D192ED03))
    z = _splitmix64(key)
    return ((z & _MASK53).astype(np.float64) + 0.5) / float(1 << 53)


class PandasNamespace(Namespace):
    def __init__(self, df: pd.DataFrame):
        self.df = df

    def col(self, name: str) -> Expr:
        return self.df[name]

    def lit(self, value: float) -> Expr:
        return value

    def exp(self, x):
        return np.exp(x)

    def log(self, x):
        return np.log(x)

    def sqrt(self, x):
        return np.sqrt(x)

    def pow(self, x, p):
        return np.power(x, p)

    def where(self, cond, a, b):
        return pd.Series(np.where(cond, a, b), index=self.df.index, dtype=float)

    def clip(self, x, lo: Optional[float], hi: Optional[float]):
        if np.isscalar(x):
            return float(np.clip(x, -np.inf if lo is None else lo, np.inf if hi is None else hi))
        return x.clip(lower=lo, upper=hi)

    def map_values(self, name: str, mapping: Mapping[Any, float], default: float):
        return self.df[name].map(mapping).astype(float).fillna(default)


class PandasBackend(Backend):
    name = "pandas"

    def ns(self, df):
        return PandasNamespace(df)

    def assign(self, df, **exprs):
        return df.assign(**exprs)

    def add_normal_noise(self, df, id_col, seed, out_col):
        ids = df[id_col].to_numpy()
        u1 = hashed_uniform(ids, seed, 1)
        u2 = hashed_uniform(ids, seed, 2)
        z = np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)  # Box-Muller
        return df.assign(**{out_col: z})

    def add_rank_normal(self, df, col, out_col):
        return df.assign(**{out_col: stats.rank_normal(df[col].to_numpy())})

    def hash_sample(self, df, id_col, fraction, seed, columns):
        if fraction >= 1.0:
            return df[list(columns)].copy()
        u = hashed_uniform(df[id_col].to_numpy(), seed, 3)
        return df.loc[u < fraction, list(columns)].copy()

    def sums(self, df, exprs: Dict[str, Expr]):
        n = len(df)
        out = {}
        for k, v in exprs.items():
            out[k] = float(np.nansum(v)) if not np.isscalar(v) else float(v) * n
        return out

    def mean_std(self, df, col):
        s = df[col].astype(float)
        return float(s.mean()), float(s.std(ddof=0))

    def gini(self, df, score_col, label_col):
        return stats.gini(df[label_col].to_numpy(), df[score_col].to_numpy())

    def count(self, df):
        return int(len(df))

    def cast_double(self, df, cols):
        return df.astype({c: float for c in cols})

    def columns(self, df):
        return list(df.columns)

"""Utilidades estadísticas en numpy (se ejecutan sobre la muestra en el driver).

Separar esto del backend permite que el ajuste de parámetros (bisección,
Platt) sea idéntico en pandas y en PySpark.
"""
from __future__ import annotations

from typing import Callable, Optional, Tuple

import numpy as np
from scipy.stats import rankdata
from scipy.special import expit, logit as _logit, ndtri

EPS = 1e-6


def sigmoid(x):
    return expit(x)


def logit(p):
    return _logit(np.clip(p, EPS, 1 - EPS))


def auc(y: np.ndarray, score: np.ndarray) -> float:
    """AUC vía Mann-Whitney. score alto = más riesgo (más probable y=1)."""
    y = np.asarray(y).astype(bool)
    n1 = y.sum()
    n0 = y.size - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def gini(y: np.ndarray, score: np.ndarray) -> float:
    return 2.0 * auc(y, score) - 1.0


def platt_fit(x: np.ndarray, y: np.ndarray, max_iter: int = 50, tol: float = 1e-9) -> Tuple[float, float]:
    """Logística y ~ sigmoid(a + b·x) por IRLS (2 parámetros, sin dependencias)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    X = np.column_stack([np.ones_like(x), x])
    beta = np.array([_logit(np.clip(y.mean(), EPS, 1 - EPS)), 0.0])
    for _ in range(max_iter):
        p = expit(X @ beta)
        w = np.clip(p * (1 - p), 1e-12, None)
        grad = X.T @ (y - p)
        H = X.T @ (X * w[:, None])
        step = np.linalg.solve(H, grad)
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            break
    return float(beta[0]), float(beta[1])


def bisect_increasing(
    f: Callable[[float], float], target: float, lo: float, hi: float,
    tol: float = 0.0025, max_iter: int = 60,
) -> Tuple[float, float]:
    """Busca x con f(x) ≈ target, asumiendo f creciente en [lo, hi]."""
    f_lo, f_hi = f(lo), f(hi)
    if target <= f_lo:
        return lo, f_lo
    if target >= f_hi:
        return hi, f_hi
    x, fx = lo, f_lo
    for _ in range(max_iter):
        x = 0.5 * (lo + hi)
        fx = f(x)
        if abs(fx - target) < tol:
            break
        if fx < target:
            lo = x
        else:
            hi = x
    return x, fx


def rank_normal(values: np.ndarray) -> np.ndarray:
    n = len(values)
    return ndtri((rankdata(values) - 0.5) / n)


def weighted_quantile(values: np.ndarray, q: float, weights: Optional[np.ndarray] = None) -> float:
    order = np.argsort(values)
    v = np.asarray(values)[order]
    w = np.ones_like(v) if weights is None else np.asarray(weights, dtype=float)[order]
    cw = np.cumsum(w) / w.sum()
    idx = np.searchsorted(cw, q, side="left")
    return float(v[min(idx, len(v) - 1)])

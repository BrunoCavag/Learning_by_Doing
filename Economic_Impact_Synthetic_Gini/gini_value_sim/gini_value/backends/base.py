"""Contrato de backend.

La lógica de negocio (pricing, valuación, generadores) se escribe UNA sola vez
usando un `Namespace` de expresiones. Cada backend traduce esas expresiones a su
librería: en pandas una expresión es una `pd.Series`, en PySpark es una
`pyspark.sql.Column`. Los operadores aritméticos (+, -, *, /, <=, &) funcionan
igual en ambos; lo que difiere (exp, where, clip, map...) lo resuelve el Namespace.

Agregar un backend nuevo (p.ej. Polars) = implementar `Namespace` y `Backend`.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import pandas as pd

Expr = Any  # pd.Series | pyspark.sql.Column | escalar


class Namespace(ABC):
    """Funciones vectorizadas ligadas a un DataFrame concreto."""

    @abstractmethod
    def col(self, name: str) -> Expr: ...

    @abstractmethod
    def lit(self, value: float) -> Expr: ...

    @abstractmethod
    def exp(self, x: Expr) -> Expr: ...

    @abstractmethod
    def log(self, x: Expr) -> Expr: ...

    @abstractmethod
    def sqrt(self, x: Expr) -> Expr: ...

    @abstractmethod
    def pow(self, x: Expr, p: Expr) -> Expr: ...

    @abstractmethod
    def where(self, cond: Expr, a: Expr, b: Expr) -> Expr: ...

    @abstractmethod
    def clip(self, x: Expr, lo: Optional[float], hi: Optional[float]) -> Expr: ...

    @abstractmethod
    def map_values(self, name: str, mapping: Mapping[Any, float], default: float) -> Expr: ...

    # --- derivados (no requieren override) ---------------------------------
    def value(self, v) -> Expr:
        """Escalar → literal; str → columna. Permite parámetros por cliente."""
        return self.col(v) if isinstance(v, str) else self.lit(float(v))

    def sigmoid(self, x: Expr) -> Expr:
        return 1.0 / (1.0 + self.exp(-x))

    def logit(self, p: Expr, eps: float = 1e-6) -> Expr:
        p = self.clip(p, eps, 1 - eps)
        return self.log(p / (1.0 - p))

    def flag(self, cond: Expr) -> Expr:
        return self.where(cond, 1.0, 0.0)


class Backend(ABC):
    name: str = "abstract"

    # --- expresiones ---------------------------------------------------------
    @abstractmethod
    def ns(self, df) -> Namespace: ...

    @abstractmethod
    def assign(self, df, **exprs: Expr): ...

    # --- ruido reproducible (números aleatorios comunes) ---------------------
    @abstractmethod
    def add_normal_noise(self, df, id_col: str, seed: int, out_col: str): ...

    @abstractmethod
    def add_rank_normal(self, df, col: str, out_col: str): ...

    # --- muestra al driver ---------------------------------------------------
    @abstractmethod
    def hash_sample(self, df, id_col: str, fraction: float, seed: int,
                    columns: Sequence[str]) -> pd.DataFrame: ...

    # --- agregaciones --------------------------------------------------------
    @abstractmethod
    def sums(self, df, exprs: Dict[str, Expr]) -> Dict[str, float]: ...

    @abstractmethod
    def mean_std(self, df, col: str) -> Tuple[float, float]: ...

    @abstractmethod
    def gini(self, df, score_col: str, label_col: str) -> float: ...

    @abstractmethod
    def count(self, df) -> int: ...

    # --- utilidades ------------------------------------------------------------
    def cache(self, df):
        return df

    def unpersist(self, df) -> None:
        return None

    @abstractmethod
    def cast_double(self, df, cols: Iterable[str]): ...

    @abstractmethod
    def columns(self, df) -> Sequence[str]: ...

"""Backend PySpark.

Diseño para escala:
- Toda la lógica fila a fila se traduce a expresiones `Column` (sin UDFs), salvo
  `add_rank_normal`, que necesita Φ⁻¹ (pandas_udf) y un orden global.
- El ruido es una función hash de (id, seed): reproducible, independiente del
  particionado, y permite números aleatorios comunes entre niveles de Gini.
- La calibración de parámetros (bisección, Platt, cutoffs) ocurre sobre una
  muestra hash-determinista que se trae al driver como pandas.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import pandas as pd

from .base import Backend, Expr, Namespace

try:  # import perezoso: el paquete funciona sin pyspark instalado
    from pyspark.sql import Column, DataFrame, Window
    from pyspark.sql import functions as F
    from pyspark.sql.types import DoubleType
except ImportError:  # pragma: no cover
    F = None

_MASK53 = (1 << 53) - 1
_TWO53 = float(1 << 53)


def _require_spark():
    if F is None:
        raise ImportError("pyspark no está instalado: pip install pyspark")


def _hashed_uniform(id_col: str, seed: int, salt: int):
    h = F.xxhash64(F.col(id_col).cast("string"), F.lit(int(seed)), F.lit(int(salt)))
    return (h.bitwiseAND(F.lit(_MASK53)).cast("double") + F.lit(0.5)) / F.lit(_TWO53)


class SparkNamespace(Namespace):
    def __init__(self, df):
        self.df = df

    def col(self, name):
        return F.col(name)

    def lit(self, value):
        return F.lit(value)

    def exp(self, x):
        return F.exp(x)

    def log(self, x):
        return F.log(x)

    def sqrt(self, x):
        return F.sqrt(x)

    def pow(self, x, p):
        return F.pow(x, p)

    def where(self, cond, a, b):
        a = a if isinstance(a, Column) else F.lit(a)
        b = b if isinstance(b, Column) else F.lit(b)
        return F.when(cond, a).otherwise(b).cast("double")

    def clip(self, x, lo, hi):
        x = x if isinstance(x, Column) else F.lit(x)
        if lo is not None:
            x = F.greatest(x, F.lit(lo))
        if hi is not None:
            x = F.least(x, F.lit(hi))
        return x

    def map_values(self, name, mapping: Mapping[Any, float], default: float):
        if not mapping:
            return F.lit(float(default))
        kv = []
        for k, v in mapping.items():
            kv += [F.lit(k), F.lit(float(v))]
        return F.coalesce(F.element_at(F.create_map(*kv), F.col(name)), F.lit(float(default)))


class SparkBackend(Backend):
    name = "spark"

    def __init__(self, spark=None):
        _require_spark()
        self.spark = spark

    def ns(self, df):
        return SparkNamespace(df)

    def assign(self, df, **exprs):
        cols = {k: (v if isinstance(v, Column) else F.lit(v)) for k, v in exprs.items()}
        return df.withColumns(cols)

    def add_normal_noise(self, df, id_col, seed, out_col):
        u1 = _hashed_uniform(id_col, seed, 1)
        u2 = _hashed_uniform(id_col, seed, 2)
        z = F.sqrt(F.lit(-2.0) * F.log(u1)) * F.cos(F.lit(2.0 * math.pi) * u2)
        return df.withColumn(out_col, z)

    def add_rank_normal(self, df, col, out_col):
        # Advertencia: Window sin partición = orden global en un solo ejecutor.
        # Para datos muy grandes prefiera anchor_transform="logit_std".
        from pyspark.sql.functions import pandas_udf

        @pandas_udf(DoubleType())
        def _ndtri(u: pd.Series) -> pd.Series:
            from scipy.special import ndtri
            return pd.Series(ndtri(u.to_numpy()))

        n = df.count()
        w = Window.orderBy(F.col(col))
        u = (F.rank().over(w) - F.lit(0.5)) / F.lit(float(n))
        return df.withColumn("_gv_u", u).withColumn(out_col, _ndtri(F.col("_gv_u"))).drop("_gv_u")

    def hash_sample(self, df, id_col, fraction, seed, columns):
        sdf = df if fraction >= 1.0 else df.filter(_hashed_uniform(id_col, seed, 3) < F.lit(fraction))
        return sdf.select(*columns).toPandas()

    def sums(self, df, exprs: Dict[str, Expr]):
        aggs = [F.sum(v if isinstance(v, Column) else F.lit(v)).alias(k) for k, v in exprs.items()]
        row = df.agg(*aggs).collect()[0].asDict()
        return {k: (float(v) if v is not None else 0.0) for k, v in row.items()}

    def mean_std(self, df, col):
        r = df.agg(F.mean(col).alias("m"), F.stddev_pop(col).alias("s")).collect()[0]
        return float(r["m"]), float(r["s"])

    def gini(self, df, score_col, label_col):
        from pyspark.ml.evaluation import BinaryClassificationEvaluator

        ev = BinaryClassificationEvaluator(rawPredictionCol=score_col, labelCol=label_col,
                                           metricName="areaUnderROC", numBins=10000)
        tmp = df.select(F.col(score_col).cast("double").alias(score_col),
                        F.col(label_col).cast("double").alias(label_col))
        return 2.0 * ev.evaluate(tmp) - 1.0

    def count(self, df):
        return int(df.count())

    def cache(self, df):
        return df.cache()

    def unpersist(self, df):
        df.unpersist()

    def cast_double(self, df, cols):
        return df.withColumns({c: F.col(c).cast("double") for c in cols})

    def columns(self, df):
        return list(df.columns)

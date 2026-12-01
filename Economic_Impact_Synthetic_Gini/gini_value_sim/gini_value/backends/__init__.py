"""Selección de backend: get_backend("pandas") | get_backend("spark", spark=session)."""
from .base import Backend, Namespace
from .pandas_backend import PandasBackend


def get_backend(name: str = "pandas", **kwargs) -> Backend:
    name = name.lower()
    if name == "pandas":
        return PandasBackend()
    if name in ("spark", "pyspark"):
        from .spark_backend import SparkBackend
        return SparkBackend(**kwargs)
    raise ValueError(f"Backend desconocido: {name!r}. Opciones: 'pandas', 'spark'.")


__all__ = ["Backend", "Namespace", "PandasBackend", "get_backend"]

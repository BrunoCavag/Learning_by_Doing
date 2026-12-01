"""Contrato de perspectiva (originación, portafolio, ...).

El orquestador (simulation.Simulator) no sabe nada de negocio: genera la PD
sintética y delega en la perspectiva. Para agregar portafolio basta con
implementar esta interfaz; generador, calibración, backends y reportes no cambian.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence

import pandas as pd

from ..backends.base import Backend
from ..config import ColumnMap


@dataclass
class EvalContext:
    backend: Backend
    cols: ColumnMap
    pd_col: str          # columna con la PD a evaluar (real o sintética)
    meta: Dict[str, Any]  # réplica, Gini objetivo, (a, b), etc. — se copia en cada fila


class Perspective(ABC):
    name = "abstract"

    @abstractmethod
    def required_columns(self, cols: ColumnMap) -> Sequence[str]: ...

    def prepare(self, backend: Backend, df, cols: ColumnMap):
        """Columnas derivadas fijas (se calculan una sola vez)."""
        return df

    def calibrate(self, reference_sample: pd.DataFrame, cols: ColumnMap) -> None:
        """Ajustes que dependen del modelo real (p. ej. objetivos de riesgo)."""

    @abstractmethod
    def evaluate(self, df, sample: pd.DataFrame, ctx: EvalContext) -> List[Dict[str, Any]]:
        """Devuelve filas de métricas (una por política × escenario × palanca)."""

"""Perspectiva de portafolio (behavior) — EN STAND-BY.

Deja definida la interfaz para la siguiente iteración. Se enchufa en el
Simulator exactamente igual que OriginationPerspective: generador, calibración,
backends, pricing y reportes se reutilizan sin cambios.

Diferencias clave frente a originación:
- y observado para todo el stock (no hay problema de rechazados).
- Sesgo de intervención: acciones pasadas (aumentos de línea, campañas) se
  decidieron con el score viejo y afectaron y. Opciones: excluir intervenidos o
  dejarlos fijos y simular solo sobre los no intervenidos.
- El modelo no aprueba/rechaza: mueve PALANCAS (abajo).
- Repricing solo donde el contrato lo permite (revolventes con tasa revisable,
  renovaciones, refinanciaciones, preaprobados).

Cada palanca implementa `exprs(ns, ctx, cutoffs) -> dict[str, expr]` para sumar
en la misma pasada única que usa originación.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from ..config import ColumnMap
from ..pricing import PricingEngine, PricingScenario
from ..valuation import ValuationModel
from .base import EvalContext, Perspective


@dataclass(frozen=True)
class PortfolioColumns:
    """Columnas adicionales que necesitará portafolio."""
    line_limit: str = "line_limit"          # línea actual (revolventes)
    balance: str = "balance"                # saldo a t0
    ccf: Optional[str] = "ccf"              # factor de uso de la línea incremental
    intervened_flag: Optional[str] = "intervened_flag"  # recibió acción en la ventana
    repriceable_flag: Optional[str] = "repriceable_flag"
    stage: Optional[str] = "ifrs9_stage"


class PortfolioLever(ABC):
    name = "abstract"

    @abstractmethod
    def cutoff(self, sample, scenario: str) -> float: ...

    @abstractmethod
    def exprs(self, ns, cols: ColumnMap, pcols: PortfolioColumns, pricing: PricingEngine,
              valuation: ValuationModel, scenario: PricingScenario, cutoff: float) -> Dict[str, Any]: ...


class LineIncreaseLever(PortfolioLever):
    """(i) +X% de línea al top q% por PD sintética (o a PD ≤ umbral).
    Utilidad incremental = margen·CCF·ΔLínea − y·LGD·CCF·ΔLínea − costos."""
    name = "line_increase"

    def __init__(self, increase_pct: float = 0.3, top_share: float = 0.3):
        self.increase_pct, self.top_share = increase_pct, top_share

    def cutoff(self, sample, scenario):
        raise NotImplementedError("Siguiente iteración")

    def exprs(self, *a, **k):
        raise NotImplementedError("Siguiente iteración")


class PreapprovedOfferLever(PortfolioLever):
    """(ii) Preaprobados / venta cruzada a clientes vigentes con PD ≤ umbral."""
    name = "preapproved_offer"

    def cutoff(self, sample, scenario):
        raise NotImplementedError

    def exprs(self, *a, **k):
        raise NotImplementedError


class CollectionsPriorityLever(PortfolioLever):
    """(iii) Priorización de cobranza temprana por PD: recupero incremental por capacidad fija."""
    name = "collections_priority"

    def cutoff(self, sample, scenario):
        raise NotImplementedError

    def exprs(self, *a, **k):
        raise NotImplementedError


class ProvisionLever(PortfolioLever):
    """(iv) Provisiones ECL = PD·LGD·EAD vs pérdida realizada; costo de mala calibración;
    opcional: cambio de stage IFRS 9 por incremento significativo de riesgo."""
    name = "provisions"

    def cutoff(self, sample, scenario):
        return float("inf")

    def exprs(self, *a, **k):
        raise NotImplementedError


class PortfolioPerspective(Perspective):
    name = "portfolio"

    def __init__(self, pricing: PricingEngine, valuation: ValuationModel, levers: Sequence[PortfolioLever],
                 pcols: PortfolioColumns = PortfolioColumns(),
                 scenarios: Sequence[PricingScenario] = (PricingScenario.FIXED_RATE,)):
        self.pricing, self.valuation, self.levers = pricing, valuation, list(levers)
        self.pcols, self.scenarios = pcols, list(scenarios)

    def required_columns(self, cols: ColumnMap):
        return [cols.id, cols.label, cols.pd, cols.ead, self.pcols.balance]

    def evaluate(self, df, sample, ctx: EvalContext) -> List[Dict[str, Any]]:
        raise NotImplementedError(
            "Portafolio en stand-by. Implementar: (1) filtro de intervenidos, "
            "(2) cutoffs por palanca sobre la muestra, (3) exprs por palanca en una pasada, "
            "(4) filas con el mismo esquema que originación.")

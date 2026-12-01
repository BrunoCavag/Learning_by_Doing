"""Configuración central del simulador.

Todo lo que el usuario puede querer cambiar vive aquí como dataclasses:
nombres de columnas, parámetros de pricing, grilla de Gini, réplicas, etc.
Los módulos no leen constantes "mágicas": reciben estos objetos.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple, Union

# Un parámetro numérico puede ser un escalar (igual para todos) o el nombre de
# una columna (valor por cliente). Los módulos resuelven ambos casos.
NumOrCol = Union[float, str]


@dataclass(frozen=True)
class ColumnMap:
    """Mapeo de nombres de columnas de TU tabla a los roles que usa el simulador."""

    id: str = "loan_id"                    # identificador único (se usa para ruido reproducible)
    label: str = "default_flag"            # y: 1 = default en la ventana de desempeño
    pd: str = "pd_model"                   # PD del modelo actual (calibrada)
    rate: str = "rate_disbursed"           # tasa anual desembolsada (decimal, 0.35 = 35%)
    ead: str = "amount_disbursed"          # monto / exposición
    lgd: str = "lgd"                       # LGD (columna) — puede sustituirse por escalar en PricingConfig
    segment: Optional[str] = "segment"     # segmento para calibración / reportes (opcional)
    term_months: Optional[str] = "term_months"      # plazo (solo valuación amortizable)
    default_month: Optional[str] = "default_month"  # mes de default observado (opcional)


@dataclass(frozen=True)
class PricingConfig:
    """Parámetros de la fórmula de pricing (ver pricing.FormulaPricingEngine).

    r = [PD·LGD + c_f + c_op + k·(h − c_f)] / (1 − PD)

    Cada parámetro acepta un escalar o el nombre de una columna.
    """

    lgd: NumOrCol = "lgd"
    funding_rate: NumOrCol = 0.06      # c_f: costo de fondeo anual
    opex_rate: NumOrCol = 0.05         # c_op: costo operativo anual sobre saldo
    capital_ratio: NumOrCol = 0.10     # k: capital asignado por unidad de exposición
    hurdle_rate: NumOrCol = 0.15       # h: ROE objetivo
    min_rate: Optional[float] = None   # piso comercial
    max_rate: Optional[float] = None   # tope regulatorio / comercial
    use_commercial_spread: bool = True  # conservar e_i = r_i^0 − f(PD_i^0) (recomendado)


@dataclass(frozen=True)
class ValuationConfig:
    """Parámetros de la capa de valuación (utilidad por crédito)."""

    kind: str = "one_period"            # "one_period" | "amortizing_npv"
    discount_rate: Optional[NumOrCol] = None  # None → c_f + k·(h − c_f)
    default_month_assumption: int = 6   # si no hay columna default_month
    include_capital_charge: bool = True


@dataclass(frozen=True)
class GeneratorConfig:
    """Cómo se construye el score sintético."""

    kind: str = "anchored"             # "anchored" | "binormal"
    anchor_transform: str = "logit_std"  # "logit_std" (escalable) | "rank_normal"
    improve_dispersion: float = 1.0     # σ_m: dispersión del multiplicador de señal al mejorar (0 = determinista)
    localized_window: Optional[Tuple[float, float]] = None  # p.ej. (0.5, 0.8) cuantiles de riesgo
    gini_tolerance: float = 0.0005      # tolerancia de bisección (en Gini, 0.0005 = 0.05 pts)
    max_iter: int = 60


@dataclass(frozen=True)
class CalibrationConfig:
    """Mapeo score → PD y eje de (des)calibración."""

    method: str = "platt"               # regresión logística sobre el score sintético
    by_segment: bool = False
    min_segment_size: int = 2000
    # Grilla (a, b): PD' = sigmoid(a + b·logit(PD)). (0, 1) = bien calibrado.
    grid: Sequence[Tuple[float, float]] = ((0.0, 1.0),)


@dataclass(frozen=True)
class SimulationConfig:
    """Parámetros del experimento Monte Carlo."""

    gini_deltas: Sequence[float] = (-0.10, -0.05, 0.0, 0.05, 0.10)  # relativo al Gini real
    target_ginis: Optional[Sequence[float]] = None  # si se define, ignora gini_deltas
    n_replicates: int = 50
    seed: int = 20261129
    sample_fraction: float = 1.0        # fracción para ajustar parámetros/cutoffs (Spark: 0.05–0.2)
    sample_seed: int = 7
    validate_full_gini: bool = False    # recalcular Gini logrado sobre la data completa (costoso en Spark)
    generator: GeneratorConfig = field(default_factory=GeneratorConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)

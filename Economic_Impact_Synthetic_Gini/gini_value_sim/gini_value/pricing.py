"""Motor de pricing intercambiable.

Contrato: `rate(ns, pd_expr) -> expresión de tasa anual`.

- FormulaPricingEngine: fórmula de equilibrio con ROE objetivo
      r = [PD·LGD + c_f + c_op + k·(h − c_f)] / (1 − PD)
- CallablePricingEngine: envuelve cualquier función f(ns, pd_expr, cfg) — aquí
  se conecta el motor de pricing real del banco sin tocar el resto del código.

Escenarios (ver PricingScenario):
- FIXED_RATE: se mantiene la tasa desembolsada r_i^0.
- REPRICED:   r_i = clip(f(PD_i^sint) + e_i), con e_i = r_i^0 − f(PD_i^0) el
              spread comercial residual (descuentos, campañas, negociación).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum
from typing import Callable

from . import columns as C
from .config import ColumnMap, PricingConfig


class PricingScenario(str, Enum):
    FIXED_RATE = "fixed_rate"
    REPRICED = "repriced"


class PricingEngine(ABC):
    def __init__(self, cfg: PricingConfig):
        self.cfg = cfg

    @abstractmethod
    def rate(self, ns, pd_expr):
        """Tasa 'técnica' sin spread comercial ni topes."""

    # --- comunes a cualquier motor ----------------------------------------------
    def spread_expression(self, ns, cols: ColumnMap):
        """e_i = r_i^0 − f(PD_i^0). Se calcula una vez al preparar la data."""
        if not self.cfg.use_commercial_spread:
            return 0.0
        return ns.col(cols.rate) - self.rate(ns, ns.col(cols.pd))

    def scenario_rate(self, ns, pd_expr, scenario: PricingScenario, cols: ColumnMap):
        if scenario == PricingScenario.FIXED_RATE:
            return ns.col(cols.rate)
        r = self.rate(ns, pd_expr)
        if self.cfg.use_commercial_spread:
            r = r + ns.col(C.SPREAD)
        return ns.clip(r, self.cfg.min_rate, self.cfg.max_rate)

    def capped_flag(self, ns, pd_expr, cols: ColumnMap):
        """1 si la tasa recalculada choca con piso o tope (valor no capturable)."""
        if self.cfg.min_rate is None and self.cfg.max_rate is None:
            return 0.0
        r = self.rate(ns, pd_expr) + (ns.col(C.SPREAD) if self.cfg.use_commercial_spread else 0.0)
        lo = -1e9 if self.cfg.min_rate is None else self.cfg.min_rate
        hi = 1e9 if self.cfg.max_rate is None else self.cfg.max_rate
        return ns.flag((r < lo) | (r > hi))


class FormulaPricingEngine(PricingEngine):
    def rate(self, ns, pd_expr):
        c = self.cfg
        lgd = ns.value(c.lgd)
        cf, cop = ns.value(c.funding_rate), ns.value(c.opex_rate)
        k, h = ns.value(c.capital_ratio), ns.value(c.hurdle_rate)
        pd_ = ns.clip(pd_expr, 1e-6, 0.999)
        return (pd_ * lgd + cf + cop + k * (h - cf)) / (1.0 - pd_)


class CallablePricingEngine(PricingEngine):
    """Conecta un motor externo: fn(ns, pd_expr, cfg) -> expresión de tasa.

    Ejemplo:
        def motor_bcp(ns, pd, cfg):
            return tarifario_base + 1.1 * pd * ns.col("lgd") + ...
        engine = CallablePricingEngine(PricingConfig(), motor_bcp)
    """

    def __init__(self, cfg: PricingConfig, fn: Callable):
        super().__init__(cfg)
        self.fn = fn

    def rate(self, ns, pd_expr):
        return self.fn(ns, pd_expr, self.cfg)

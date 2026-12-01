"""Capa económica: utilidad por crédito.

Contrato: `components(ns, rate, y) -> {income, loss, cost, profit}` en unidades
monetarias por fila. `y` es una expresión: el default REAL (para medir el
resultado) o la PD (para la utilidad ESPERADA que usa la política de corte).
Ambas valuaciones son lineales en y: V = (1−y)·V_bueno + y·V_malo.

Regla de oro: el resultado se mide siempre con el y observado. La PD sintética
solo decide a quién aprobar y a qué tasa.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Type

from .config import ColumnMap, PricingConfig, ValuationConfig

VALUATIONS: Dict[str, Type["ValuationModel"]] = {}


def register_valuation(name):
    def deco(cls):
        VALUATIONS[name] = cls
        return cls
    return deco


def build_valuation(cfg: ValuationConfig, pricing_cfg: PricingConfig, cols: ColumnMap):
    return VALUATIONS[cfg.kind](cfg, pricing_cfg, cols)


class ValuationModel(ABC):
    required_columns: tuple = ()

    def __init__(self, cfg: ValuationConfig, pricing_cfg: PricingConfig, cols: ColumnMap):
        self.cfg, self.p, self.cols = cfg, pricing_cfg, cols

    @abstractmethod
    def components(self, ns, rate, y) -> Dict[str, object]: ...

    def _capital_charge(self, ns):
        if not self.cfg.include_capital_charge:
            return 0.0
        return ns.value(self.p.capital_ratio) * (ns.value(self.p.hurdle_rate) - ns.value(self.p.funding_rate))


@register_valuation("one_period")
class OnePeriodValuation(ValuationModel):
    """Horizonte de 12 meses, consistente con la PD a 12m y la fórmula de pricing.

    income = (1−y)·r·EAD ; loss = y·LGD·EAD ; cost = (c_f + c_op + k·(h−c_f))·EAD
    Con la tasa de equilibrio y spread 0, la utilidad esperada es 0: la utilidad
    reportada es utilidad económica por encima del ROE objetivo.
    """

    def components(self, ns, rate, y):
        ead = ns.col(self.cols.ead)
        lgd = ns.value(self.p.lgd)
        income = (1.0 - y) * rate * ead
        loss = y * lgd * ead
        cost = (ns.value(self.p.funding_rate) + ns.value(self.p.opex_rate) + self._capital_charge(ns)) * ead
        return {"income": income, "loss": loss, "cost": cost, "profit": income - loss - cost}


@register_valuation("amortizing_npv")
class AmortizingNPVValuation(ValuationModel):
    """VPN de un préstamo a cuota fija (sistema francés), mensual.

    i = r/12, d = tasa de descuento/12, n = plazo, m = mes de default.
    Cuota A = P·i / (1 − (1+i)^−n);  AF(k) = (1 − (1+d)^−k)/d
    Saldo tras k cuotas B_k = P·[(1+i)^n − (1+i)^k] / [(1+i)^n − 1]
    VPN_bueno = A·AF(n) − P
    VPN_malo  = A·AF(m−1) + (1−LGD)·B_{m−1}·(1+d)^−m − P
    Costo operativo ≈ c_op · P · (n/12) · 0.5 (saldo medio).
    El costo de capital entra vía la tasa de descuento: d = c_f + k·(h − c_f).
    """

    required_columns = ("term_months",)

    def components(self, ns, rate, y):
        c = self.cols
        P = ns.col(c.ead)
        n = ns.col(c.term_months)
        lgd = ns.value(self.p.lgd)
        if c.default_month:
            m = ns.clip(ns.col(c.default_month), 1.0, None)
        else:
            m = float(self.cfg.default_month_assumption)
        if self.cfg.discount_rate is not None:
            d_annual = ns.value(self.cfg.discount_rate)
        else:
            d_annual = ns.value(self.p.funding_rate) + self._capital_charge(ns)
        i = ns.clip(rate, 1e-6, None) / 12.0
        d = d_annual / 12.0
        A = P * i / (1.0 - ns.pow(1.0 + i, -n))
        af_n = (1.0 - ns.pow(1.0 + d, -n)) / d
        af_m = (1.0 - ns.pow(1.0 + d, -(m - 1.0))) / d
        growth_n = ns.pow(1.0 + i, n)
        bal = P * (growth_n - ns.pow(1.0 + i, m - 1.0)) / (growth_n - 1.0)
        disc_m = ns.pow(1.0 + d, -m)
        npv_good = A * af_n - P
        loss_bad = lgd * bal * disc_m
        npv_bad = A * af_m + (1.0 - lgd) * bal * disc_m - P
        cost = ns.value(self.p.opex_rate) * P * (n / 12.0) * 0.5
        profit = (1.0 - y) * npv_good + y * npv_bad - cost
        loss = y * loss_bad
        return {"income": profit + loss + cost, "loss": loss, "cost": cost, "profit": profit}

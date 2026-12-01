"""Perspectiva de originación (applicant) sobre la población de aprobados históricos.

Para cada (política × escenario de pricing):
1. En la muestra: utilidad ESPERADA con la PD sintética → cutoff de la política.
2. En la data completa: aplica el cutoff y mide el resultado con el y REAL.
Todo se agrega en UNA sola pasada (un solo `agg` en Spark).
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence

from .. import columns as C
from ..backends.pandas_backend import PandasNamespace
from ..config import ColumnMap
from ..policies import Policy, exp_profit_col
from ..pricing import PricingEngine, PricingScenario
from ..takeup import ConstantTakeUp, TakeUpModel
from ..valuation import AmortizingNPVValuation, ValuationModel
from .base import EvalContext, Perspective

_METRICS = ("n", "ead", "bads", "loss", "income", "cost", "profit", "rate_ead", "capped", "exp_loss")


class OriginationPerspective(Perspective):
    name = "origination"

    def __init__(self, pricing: PricingEngine, valuation: ValuationModel, policies: Sequence[Policy],
                 scenarios: Sequence[PricingScenario] = (PricingScenario.FIXED_RATE, PricingScenario.REPRICED),
                 take_up: TakeUpModel = None):
        self.pricing, self.valuation = pricing, valuation
        self.take_up = take_up or ConstantTakeUp()
        self.policies, self.scenarios = list(policies), [PricingScenario(s) for s in scenarios]

    # ------------------------------------------------------------------ setup
    def required_columns(self, cols: ColumnMap):
        req = [cols.id, cols.label, cols.pd, cols.rate, cols.ead]
        if isinstance(self.pricing.cfg.lgd, str):
            req.append(self.pricing.cfg.lgd)
        if isinstance(self.valuation, AmortizingNPVValuation):
            req.append(cols.term_months)
            if cols.default_month:
                req.append(cols.default_month)
        return req

    def prepare(self, backend, df, cols):
        ns = backend.ns(df)
        return backend.assign(df, **{C.SPREAD: self.pricing.spread_expression(ns, cols)})

    def calibrate(self, reference_sample, cols):
        for p in self.policies:
            p.calibrate(reference_sample, cols.ead, self.pricing.cfg.lgd)

    # --------------------------------------------------------------- evaluate
    def _cutoffs(self, sample, cols) -> Dict[tuple, float]:
        pns = PandasNamespace(sample)
        pd_ = pns.col(C.PD)
        for sc in self.scenarios:
            rate = self.pricing.scenario_rate(pns, pd_, sc, cols)
            sample[exp_profit_col(sc.value)] = self.valuation.components(pns, rate, pd_)["profit"]
        out = {}
        for p in self.policies:
            shared = None if p.depends_on_scenario else p.cutoff(sample, self.scenarios[0].value, cols.ead, self.pricing.cfg.lgd)
            for sc in self.scenarios:
                out[(p.name, sc.value)] = shared if shared is not None else p.cutoff(sample, sc.value, cols.ead, self.pricing.cfg.lgd)
        return out

    def evaluate(self, df, sample, ctx: EvalContext) -> List[Dict[str, Any]]:
        cols, be = ctx.cols, ctx.backend
        cutoffs = self._cutoffs(sample.copy(), cols)

        ns = be.ns(df)
        y, pd_, ead = ns.col(cols.label), ns.col(C.PD), ns.col(cols.ead)
        lgd = ns.value(self.pricing.cfg.lgd)
        exprs: Dict[str, Any] = {"total|n": 1.0, "total|ead": ead, "total|bads": y}
        for sc in self.scenarios:
            rate = self.pricing.scenario_rate(ns, pd_, sc, cols)
            comp = self.valuation.components(ns, rate, y)
            repriced = sc == PricingScenario.REPRICED
            capped = self.pricing.capped_flag(ns, pd_, cols) if repriced else 0.0
            tw = self.take_up.weight(ns, rate, ns.col(cols.rate)) if repriced else 1.0
            for p in self.policies:
                a = ns.flag(pd_ <= cutoffs[(p.name, sc.value)]) * tw
                k = f"{p.name}|{sc.value}|"
                exprs.update({
                    k + "n": a, k + "ead": a * ead, k + "bads": a * y,
                    k + "loss": a * comp["loss"], k + "income": a * comp["income"],
                    k + "cost": a * comp["cost"], k + "profit": a * comp["profit"],
                    k + "rate_ead": a * rate * ead, k + "capped": a * capped,
                    k + "exp_loss": a * pd_ * lgd * ead,
                })
        s = be.sums(df, exprs)

        rows = []
        n_tot, ead_tot = s["total|n"], s["total|ead"]
        for p in self.policies:
            for sc in self.scenarios:
                k = f"{p.name}|{sc.value}|"
                m = {x: s[k + x] for x in _METRICS}
                n, e = max(m["n"], 1e-12), max(m["ead"], 1e-12)
                rows.append({
                    **ctx.meta, "perspective": self.name, "policy": p.name, "scenario": sc.value,
                    "cutoff_pd": cutoffs[(p.name, sc.value)],
                    "n_approved": m["n"], "approval_rate": m["n"] / n_tot,
                    "ead_approved": m["ead"], "ead_share": m["ead"] / ead_tot,
                    "bad_rate": m["bads"] / n, "loss": m["loss"], "income": m["income"],
                    "cost": m["cost"], "profit": m["profit"], "avg_rate": m["rate_ead"] / e,
                    "roa": m["profit"] / e, "loss_rate": m["loss"] / e,
                    "expected_loss_rate": m["exp_loss"] / e, "pct_capped": m["capped"] / n,
                })
        return rows

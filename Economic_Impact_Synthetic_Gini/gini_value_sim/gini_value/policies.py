"""Políticas de decisión (originación): devuelven un cutoff t en PD.

Se aprueba si PD_sintética ≤ t. El cutoff se determina sobre la muestra del
driver (pandas), así que funciona igual con cualquier backend.

Como solo trabajamos con aprobados históricos (rechazados excluidos), "aprobar"
significa conservar una parte de la población desembolsada. Por eso la política
base debe aprobar < 100% (p. ej. 80–90%): deja espacio para que un mejor modelo
gane volumen bajo apetito de riesgo fijo.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np
import pandas as pd

from . import columns as C
from . import stats


def exp_profit_col(scenario: str) -> str:
    return f"gv_exp_profit_{scenario}"


class Policy(ABC):
    name = "abstract"
    depends_on_scenario = False  # True si el cutoff depende del escenario de pricing

    def calibrate(self, reference_sample: pd.DataFrame, ead_col: str, lgd_col: str) -> None:
        """Fija objetivos a partir del modelo real (se llama una vez)."""

    @abstractmethod
    def cutoff(self, sample: pd.DataFrame, scenario: str, ead_col: str, lgd_col: str) -> float: ...


class FixedApprovalRate(Policy):
    """R1: misma tasa de aprobación (volumen constante) → mide Δpérdida / Δmargen."""

    def __init__(self, approval_rate: float = 0.85, weight: str = "count", name: Optional[str] = None):
        self.approval_rate, self.weight = approval_rate, weight
        self.name = name or f"fixed_approval_{approval_rate:.0%}"

    def cutoff(self, sample, scenario, ead_col, lgd_col):
        w = sample[ead_col].to_numpy() if self.weight == "ead" else None
        return stats.weighted_quantile(sample[C.PD].to_numpy(), self.approval_rate, w)


class FixedRiskAppetite(Policy):
    """R2: máximo volumen manteniendo el riesgo esperado ≤ objetivo → mide Δventa.

    metric: "expected_bad_rate" (media de PD) | "expected_loss_rate" (Σ PD·LGD·EAD / Σ EAD).
    Si target es None, se toma el nivel del modelo REAL aprobando reference_approval_rate.
    """

    def __init__(self, metric: str = "expected_bad_rate", target: Optional[float] = None,
                 reference_approval_rate: float = 0.85, name: Optional[str] = None):
        self.metric, self.target = metric, target
        self.reference_approval_rate = reference_approval_rate
        self.name = name or f"fixed_risk_{metric}"

    def _cum_metric(self, s: pd.DataFrame, ead_col, lgd_col):
        s = s.sort_values(C.PD)
        pd_ = s[C.PD].to_numpy()
        if self.metric == "expected_bad_rate":
            m = np.cumsum(pd_) / np.arange(1, len(pd_) + 1)
        else:
            ead = s[ead_col].to_numpy()
            lgd = s[lgd_col].to_numpy() if isinstance(lgd_col, str) else float(lgd_col)
            m = np.cumsum(pd_ * lgd * ead) / np.cumsum(ead)
        return pd_, m

    def calibrate(self, reference_sample, ead_col, lgd_col):
        if self.target is None:
            pd_, m = self._cum_metric(reference_sample, ead_col, lgd_col)
            k = int(np.ceil(self.reference_approval_rate * len(pd_))) - 1
            self.target = float(m[max(k, 0)])

    def cutoff(self, sample, scenario, ead_col, lgd_col):
        if self.target is None:
            raise RuntimeError("FixedRiskAppetite sin target: llame calibrate() o fije target.")
        pd_, m = self._cum_metric(sample, ead_col, lgd_col)
        ok = np.nonzero(m <= self.target)[0]
        return float(pd_[ok[-1]]) if ok.size else float(pd_[0]) - 1e-12


class ProfitMaximizing(Policy):
    """R3: cutoff que maximiza la utilidad ESPERADA (según la propia PD del modelo). Techo teórico."""

    depends_on_scenario = True

    def __init__(self, name: str = "profit_max"):
        self.name = name

    def cutoff(self, sample, scenario, ead_col, lgd_col):
        s = sample.sort_values(C.PD)
        cum = np.cumsum(s[exp_profit_col(scenario)].to_numpy())
        k = int(np.argmax(cum))
        return float(s[C.PD].to_numpy()[k]) if cum[k] > 0 else float(s[C.PD].min()) - 1e-12

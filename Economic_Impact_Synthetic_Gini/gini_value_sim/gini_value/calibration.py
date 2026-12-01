"""Score sintético → PD, y eje de (des)calibración.

1) Platt: PD_cal = sigmoid(α + β·s), ajustado sobre la muestra (global o por
   segmento). Por construcción queda bien calibrada.
2) Eje de calibración: PD = sigmoid(a + b·logit(PD_cal)); (a, b) = (0, 1) es neutro.
   a ≠ 0 → sesgo de nivel; b ≠ 1 → pendiente (sobre/infra-dispersión).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Type

import numpy as np
import pandas as pd

from . import stats
from .config import CalibrationConfig

CALIBRATORS: Dict[str, Type["Calibrator"]] = {}


def register_calibrator(name):
    def deco(cls):
        CALIBRATORS[name] = cls
        return cls
    return deco


def build_calibrator(cfg: CalibrationConfig, label_col: str, segment_col: Optional[str]):
    return CALIBRATORS[cfg.method](cfg, label_col, segment_col)


class Calibrator(ABC):
    def __init__(self, cfg: CalibrationConfig, label_col: str, segment_col: Optional[str]):
        self.cfg, self.label, self.segment = cfg, label_col, segment_col

    @abstractmethod
    def fit(self, sample: pd.DataFrame, score_col: str) -> Dict[str, Any]: ...

    @abstractmethod
    def expression(self, ns, score_col: str, params: Dict[str, Any]): ...


@register_calibrator("platt")
class PlattCalibrator(Calibrator):
    def fit(self, sample, score_col):
        a, b = stats.platt_fit(sample[score_col].to_numpy(), sample[self.label].to_numpy())
        params = {"a": a, "b": b, "by_segment": None}
        if self.cfg.by_segment and self.segment:
            seg_a, seg_b = {}, {}
            for seg, g in sample.groupby(self.segment):
                if len(g) >= self.cfg.min_segment_size and 0 < g[self.label].sum() < len(g):
                    seg_a[seg], seg_b[seg] = stats.platt_fit(g[score_col].to_numpy(), g[self.label].to_numpy())
            params["by_segment"] = {"a": seg_a, "b": seg_b}
        return params

    def expression(self, ns, score_col, p):
        s = ns.col(score_col)
        if p.get("by_segment"):
            a = ns.map_values(self.segment, p["by_segment"]["a"], p["a"])
            b = ns.map_values(self.segment, p["by_segment"]["b"], p["b"])
        else:
            a, b = p["a"], p["b"]
        return ns.sigmoid(a + b * s)


def miscalibrate(ns, pd_expr, a: float, b: float):
    """PD' = sigmoid(a + b·logit(PD))."""
    if a == 0.0 and b == 1.0:
        return pd_expr
    return ns.sigmoid(a + b * ns.logit(pd_expr))


def measured_calibration(pd_values: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    """Intercepto/pendiente de calibración (y ~ logit(PD)) y ratio PD media / DR observada."""
    a, b = stats.platt_fit(stats.logit(pd_values), y)
    return {"cal_intercept": a, "cal_slope": b,
            "pd_mean_over_dr": float(np.mean(pd_values) / max(np.mean(y), 1e-12))}

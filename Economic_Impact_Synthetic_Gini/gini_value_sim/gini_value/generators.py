"""Generadores de scores sintéticos con Gini objetivo.

Cada generador tiene dos partes:
- `fit(sample, target_gini)`: ajusta su parámetro sobre la muestra del driver
  (pandas/numpy) por bisección, porque el Gini es monótono en el parámetro.
- `expression(ns, params)`: devuelve la expresión del score, que se evalúa igual
  en pandas o en Spark.

Para agregar un generador: subclase de ScoreGenerator + @register_generator.
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Type

import numpy as np
import pandas as pd
from scipy.special import ndtri

from . import columns as C
from . import stats
from .backends.pandas_backend import PandasNamespace
from .config import GeneratorConfig

GENERATORS: Dict[str, Type["ScoreGenerator"]] = {}


def register_generator(name: str):
    def deco(cls):
        GENERATORS[name] = cls
        cls.name = name
        return cls
    return deco


def build_generator(cfg: GeneratorConfig, label_col: str) -> "ScoreGenerator":
    if cfg.kind not in GENERATORS:
        raise ValueError(f"Generador desconocido {cfg.kind!r}. Registrados: {list(GENERATORS)}")
    return GENERATORS[cfg.kind](cfg, label_col)


class ScoreGenerator(ABC):
    name = "abstract"

    def __init__(self, cfg: GeneratorConfig, label_col: str):
        self.cfg = cfg
        self.label = label_col

    @abstractmethod
    def fit(self, sample: pd.DataFrame, target_gini: float,
            anchor_gini: Optional[float] = None) -> Dict[str, Any]:
        """anchor_gini: Gini del modelo real en la data COMPLETA. Si se pasa, el
        objetivo se traslada a la escala de la muestra (G − (G_full − G_muestra)),
        y G = G_full devuelve exactamente el modelo real."""

    @abstractmethod
    def expression(self, ns, params: Dict[str, Any]): ...

    # helper: Gini de la expresión evaluada sobre la muestra
    def _gini_on(self, sample: pd.DataFrame, params: Dict[str, Any]) -> float:
        s = self.expression(PandasNamespace(sample), params)
        return stats.gini(sample[self.label].to_numpy(), np.asarray(s, dtype=float))


@register_generator("anchored")
class AnchoredGenerator(ScoreGenerator):
    """Anclado al modelo real (recomendado).

    Bajar Gini:  s = ρ·z + √(1−ρ²)·ε                     (ρ ∈ [0, 1])
    Subir Gini:  s = z + δ·w·y·m,  m = exp(σ_m·ε − σ_m²/2)  (δ ≥ 0)
    El término δ·y inyecta señal del desempeño realizado; el multiplicador
    log-normal m (E[m] = 1) hace que cada réplica "descubra" defaults distintos,
    de modo que la mejora también tiene dispersión Monte Carlo. Con δ = 0 se
    recupera exactamente el modelo real (continuidad en G₀).
    w = 1 dentro de la ventana localizada (cuantiles de riesgo de z), 0 fuera;
    sin ventana, w = 1 para todos.
    """

    def _window(self, sample):
        win = self.cfg.localized_window
        if win is None:
            return None, None
        z = sample[C.ANCHOR].to_numpy()
        return float(np.quantile(z, win[0])), float(np.quantile(z, win[1]))

    def expression(self, ns, p):
        z, eps, y = ns.col(C.ANCHOR), ns.col(C.NOISE), ns.col(self.label)
        w = 1.0 if p["lo"] is None else ns.flag((z >= p["lo"]) & (z <= p["hi"]))
        if p["mode"] == "degrade":
            rho = p["rho"]
            mixed = rho * z + math.sqrt(max(0.0, 1 - rho ** 2)) * eps
            return mixed if p["lo"] is None else w * mixed + (1.0 - w) * z
        sm = self.cfg.improve_dispersion
        m = ns.exp(sm * eps - 0.5 * sm ** 2) if sm > 0 else 1.0
        return z + p["delta"] * w * y * m

    def fit(self, sample, target_gini, anchor_gini=None):
        lo, hi = self._window(sample)
        base = {"lo": lo, "hi": hi}
        g_anchor = stats.gini(sample[self.label].to_numpy(), sample[C.ANCHOR].to_numpy())
        if anchor_gini is not None:
            target_gini = target_gini - (anchor_gini - g_anchor)
        tol, it = self.cfg.gini_tolerance, self.cfg.max_iter
        if abs(target_gini - g_anchor) <= tol:  # el propio modelo real
            return {**base, "mode": "degrade", "rho": 1.0, "delta": 0.0, "achieved_gini_sample": g_anchor}
        if target_gini < g_anchor:
            f = lambda r: self._gini_on(sample, {**base, "mode": "degrade", "rho": r})
            rho, g = stats.bisect_increasing(f, target_gini, 0.0, 1.0, tol, it)
            return {**base, "mode": "degrade", "rho": rho, "delta": 0.0, "achieved_gini_sample": g}
        f = lambda d: self._gini_on(sample, {**base, "mode": "improve", "delta": d})
        d_hi = 0.5
        while f(d_hi) < target_gini and d_hi < 64:
            d_hi *= 2
        delta, g = stats.bisect_increasing(f, target_gini, 0.0, d_hi, tol, it)
        return {**base, "mode": "improve", "rho": 1.0, "delta": delta, "achieved_gini_sample": g}


@register_generator("binormal")
class BinormalGenerator(ScoreGenerator):
    """Binormal puro: s | y ~ N(μ·y, 1). AUC = Φ(μ/√2) ⇒ μ = √2·Φ⁻¹((G+1)/2).

    Ignora el modelo real y los perfiles: sirve como benchmark teórico
    (Blöchlinger & Leippold, 2006) y para validar la capa económica.
    """

    def expression(self, ns, p):
        return p["mu"] * ns.col(self.label) + ns.col(C.NOISE)

    def fit(self, sample, target_gini, anchor_gini=None):
        auc = (target_gini + 1) / 2
        mu = float(math.sqrt(2) * ndtri(auc))
        p = {"mu": mu, "lo": None, "hi": None}
        p["achieved_gini_sample"] = self._gini_on(sample, p)
        return p

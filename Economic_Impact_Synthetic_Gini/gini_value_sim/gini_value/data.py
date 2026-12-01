"""Cartera sintética de aprobados para probar el pipeline (reemplazar por tu tabla)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import stats


def make_synthetic_booked(n: int = 200_000, seed: int = 0, base_logit: float = -3.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, 3))
    true_logit = base_logit + 0.9 * x[:, 0] + 0.6 * x[:, 1] + 0.5 * x[:, 2]
    y = rng.binomial(1, stats.sigmoid(true_logit))
    # el "modelo real" solo ve x1, x2 (por eso no es perfecto)
    lp = 0.9 * x[:, 0] + 0.6 * x[:, 1]
    a, b = stats.platt_fit(lp, y)
    pd_model = stats.sigmoid(a + b * lp)

    segment = rng.choice(["consumo", "tarjeta", "pyme"], size=n, p=[0.5, 0.3, 0.2])
    lgd = pd.Series(segment).map({"consumo": 0.55, "tarjeta": 0.70, "pyme": 0.45}).to_numpy()
    ead = np.round(rng.lognormal(mean=9.2, sigma=0.6, size=n), 2)
    term = rng.choice([12, 24, 36, 48], size=n)
    cf, cop, k, h = 0.06, 0.05, 0.10, 0.15
    tech = (pd_model * lgd + cf + cop + k * (h - cf)) / (1 - pd_model)
    rate = np.clip(tech + rng.normal(0.03, 0.02, n), 0.08, None)
    default_month = np.where(y == 1, rng.integers(1, 13, n), 0)
    return pd.DataFrame({
        "loan_id": np.arange(n), "default_flag": y, "pd_model": pd_model,
        "rate_disbursed": rate, "amount_disbursed": ead, "lgd": lgd,
        "segment": segment, "term_months": term, "default_month": default_month,
    })

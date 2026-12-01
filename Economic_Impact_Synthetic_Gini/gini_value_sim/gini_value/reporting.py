"""Post-proceso de resultados (pandas, independiente del backend)."""
from __future__ import annotations

from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd

KEYS = ["policy", "scenario"]
REF_GENERATORS = ("reference", "actual_model")
DELTA_METRICS = ["profit", "ead_approved", "n_approved", "loss", "income", "bad_rate", "roa", "avg_rate"]


def add_deltas(results: pd.DataFrame, metrics: Sequence[str] = DELTA_METRICS) -> pd.DataFrame:
    """Δ vs el modelo real (misma política y escenario)."""
    ref = results[results.generator == "reference"][KEYS + list(metrics)]
    out = results.merge(ref, on=KEYS, suffixes=("", "_ref"))
    for m in metrics:
        out[f"d_{m}"] = out[m] - out[f"{m}_ref"]
    out["d_gini_pts"] = 100 * (out["achieved_gini"] - out["reference_gini"])
    return out


def summarize(results: pd.DataFrame, metrics: Iterable[str] = ("d_profit", "d_ead_approved", "d_loss"),
              by: Sequence[str] = ("target_gini", "cal_a", "cal_b", "policy", "scenario"),
              q: Sequence[float] = (0.05, 0.5, 0.95)) -> pd.DataFrame:
    sim = results[~results.generator.isin(REF_GENERATORS)]
    agg = {}
    for m in metrics:
        for qq in q:
            agg[f"{m}_p{int(qq * 100)}"] = (m, lambda s, qq=qq: s.quantile(qq))
        agg[f"{m}_mean"] = (m, "mean")
    agg["achieved_gini_mean"] = ("achieved_gini", "mean")
    return sim.groupby(list(by)).agg(**agg).reset_index()


def decompose(results: pd.DataFrame) -> pd.DataFrame:
    """Efecto selección (escenario tasa fija) + efecto precio (repriced − fixed) = total."""
    d = results[~results.generator.isin(REF_GENERATORS)]
    idx = ["replicate", "target_gini", "cal_a", "cal_b", "policy"]
    p = d.pivot_table(index=idx, columns="scenario", values="d_profit").reset_index()
    if {"fixed_rate", "repriced"} <= set(p.columns):
        p["selection_effect"] = p["fixed_rate"]
        p["price_effect"] = p["repriced"] - p["fixed_rate"]
        p["total_effect"] = p["repriced"]
    return p


def value_per_gini_point(results: pd.DataFrame, window_pts: float = 5.0, metric: str = "d_profit",
                         q: Sequence[float] = (0.05, 0.5, 0.95)) -> pd.DataFrame:
    """Pendiente local Δmétrica / Δ(1 pt de Gini) alrededor del Gini real, por réplica."""
    d = results[~results.generator.isin(REF_GENERATORS) & (results.cal_a == 0) & (results.cal_b == 1)]
    d = d[np.abs(d.d_gini_pts) <= window_pts + 1e-9]
    rows = []
    for (pol, sc, rep), g in d.groupby(["policy", "scenario", "replicate"]):
        if g.d_gini_pts.nunique() >= 2:
            rows.append({"policy": pol, "scenario": sc, "replicate": rep,
                         "slope": np.polyfit(g.d_gini_pts, g[metric], 1)[0]})
    s = pd.DataFrame(rows)
    if s.empty:
        return s
    return (s.groupby(["policy", "scenario"]).slope
             .quantile(list(q)).unstack().add_prefix("slope_p").reset_index())


def plot_curves(summary: pd.DataFrame, metric: str = "d_profit", path: Optional[str] = None,
                cal=(0.0, 1.0)):
    import matplotlib.pyplot as plt

    s = summary[(summary.cal_a == cal[0]) & (summary.cal_b == cal[1])]
    pols = s.policy.unique()
    fig, axes = plt.subplots(1, len(pols), figsize=(5 * len(pols), 4), squeeze=False)
    for ax, pol in zip(axes[0], pols):
        for sc, g in s[s.policy == pol].groupby("scenario"):
            g = g.sort_values("achieved_gini_mean")
            x = 100 * g.achieved_gini_mean
            ax.plot(x, g[f"{metric}_p50"], marker="o", label=sc)
            ax.fill_between(x, g[f"{metric}_p5"], g[f"{metric}_p95"], alpha=0.2)
        ax.axhline(0, lw=0.8, color="grey")
        ax.set_title(pol)
        ax.set_xlabel("Gini (pts)")
        ax.set_ylabel(metric)
        ax.legend()
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig

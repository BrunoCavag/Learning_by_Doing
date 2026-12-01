"""Orquestador Monte Carlo. Agnóstico al backend y a la perspectiva.

Flujo:
  preparar data (anclas, spread) → referencia (modelo real)
  para cada réplica r:      ruido ε_r reproducible por id (números aleatorios comunes)
    para cada Gini objetivo G:   ajustar generador en la muestra → score sintético
      calibrar (Platt)           → PD bien calibrada
      para cada (a, b):          → PD final → perspectiva.evaluate → filas
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from . import columns as C
from . import stats
from .backends.base import Backend
from .backends.pandas_backend import PandasNamespace
from .calibration import build_calibrator, measured_calibration, miscalibrate
from .config import ColumnMap, SimulationConfig
from .generators import build_generator
from .perspectives.base import EvalContext, Perspective

log = logging.getLogger("gini_value")


class Simulator:
    def __init__(self, backend: Backend, cols: ColumnMap, perspective: Perspective,
                 cfg: SimulationConfig = SimulationConfig()):
        self.be, self.cols, self.persp, self.cfg = backend, cols, perspective, cfg
        self.generator = build_generator(cfg.generator, cols.label)
        seg = cols.segment if cfg.calibration.by_segment else None
        self.calibrator = build_calibrator(cfg.calibration, cols.label, seg)
        self.reference_gini: Optional[float] = None
        self.targets: List[float] = []

    # ------------------------------------------------------------- preparación
    def _required(self) -> List[str]:
        req = list(dict.fromkeys(self.persp.required_columns(self.cols)))
        if self.cols.segment:
            req.append(self.cols.segment)
        return req

    def prepare(self, df):
        be, c = self.be, self.cols
        missing = [x for x in self._required() if x not in be.columns(df)]
        if missing:
            raise KeyError(f"Faltan columnas: {missing}")
        numeric = [x for x in self._required() if x not in (c.id, c.segment)]
        df = be.cast_double(df, numeric)
        if self.cfg.generator.anchor_transform == "rank_normal":
            df = be.add_rank_normal(df, c.pd, C.ANCHOR)
        else:  # logit_std: monótono en PD (preserva el ranking), escalable
            df = be.assign(df, _gv_logit=be.ns(df).logit(be.ns(df).col(c.pd)))
            m, s = be.mean_std(df, "_gv_logit")
            df = be.assign(df, **{C.ANCHOR: (be.ns(df).col("_gv_logit") - m) / s})
        df = self.persp.prepare(be, df, c)
        return be.cache(df)

    def _sample_cols(self, extra=()):
        base = self._required() + [C.ANCHOR]
        if C.SPREAD not in base:
            base.append(C.SPREAD)
        return list(dict.fromkeys(base + list(extra)))

    # -------------------------------------------------------------------- run
    def run(self, df) -> pd.DataFrame:
        be, c, cfg = self.be, self.cols, self.cfg
        t0 = time.time()
        df = self.prepare(df)
        self.reference_gini = be.gini(df, c.pd, c.label)
        self.targets = (list(cfg.target_ginis) if cfg.target_ginis is not None
                        else [round(self.reference_gini + d, 6) for d in cfg.gini_deltas])
        log.info("Gini real = %.4f | objetivos = %s", self.reference_gini, self.targets)

        # Referencias:
        #  - "actual_model": la PD real tal cual (incluye su posible descalibración).
        #  - "reference": el modelo real RE-calibrado con el mismo Platt y la misma muestra
        #    que los scores sintéticos. Es contra quien se miden los Δ: en G = G_real el
        #    sintético coincide exactamente con él, y el efecto Gini queda aislado del
        #    efecto calibración del modelo vigente.
        cols_s = self._sample_cols([C.PD])
        df_act = be.assign(df, **{C.PD: be.ns(df).col(c.pd)})
        s_act = be.hash_sample(df_act, c.id, cfg.sample_fraction, cfg.sample_seed, cols_s)
        s_ref = s_act.assign(**{C.SCORE: s_act[C.ANCHOR]})
        cp = self.calibrator.fit(s_ref, C.SCORE)
        s_ref[C.PD] = np.asarray(self.calibrator.expression(PandasNamespace(s_ref), C.ANCHOR, cp), dtype=float)
        df_ref = be.assign(df, **{C.PD: self.calibrator.expression(be.ns(df), C.ANCHOR, cp)})
        self._sample_offset = self.reference_gini - stats.gini(s_ref[c.label].to_numpy(), s_ref[C.PD].to_numpy())
        self.persp.calibrate(s_ref, c)
        rows = []
        for name, d, s_ in (("actual_model", df_act, s_act), ("reference", df_ref, s_ref)):
            meta = {"replicate": -1, "generator": name, "target_gini": self.reference_gini,
                    "achieved_gini": self.reference_gini, "cal_a": 0.0, "cal_b": 1.0,
                    **measured_calibration(s_[C.PD].to_numpy(), s_[c.label].to_numpy())}
            rows += self.persp.evaluate(d, s_, EvalContext(be, c, C.PD, meta))

        for r in range(cfg.n_replicates):
            df_r = be.add_normal_noise(df, c.id, cfg.seed + r, C.NOISE)
            s_r = be.hash_sample(df_r, c.id, cfg.sample_fraction, cfg.sample_seed, self._sample_cols([C.NOISE]))
            for G in self.targets:
                rows += self._run_target(df_r, s_r, r, G)
            log.info("réplica %d/%d lista (%.1fs)", r + 1, cfg.n_replicates, time.time() - t0)

        be.unpersist(df)
        out = pd.DataFrame(rows)
        out["reference_gini"] = self.reference_gini
        return out

    def _run_target(self, df_r, s_r, r: int, G: float) -> List[Dict[str, Any]]:
        be, c, cfg = self.be, self.cols, self.cfg
        gp = self.generator.fit(s_r, G, anchor_gini=self.reference_gini)
        s_g = s_r.assign(**{C.SCORE: np.asarray(self.generator.expression(PandasNamespace(s_r), gp), dtype=float)})
        df_g = be.assign(df_r, **{C.SCORE: self.generator.expression(be.ns(df_r), gp)})
        cp = self.calibrator.fit(s_g, C.SCORE)
        s_g = s_g.assign(**{C.PD_CAL: self.calibrator.expression(PandasNamespace(s_g), C.SCORE, cp)})
        df_g = be.assign(df_g, **{C.PD_CAL: self.calibrator.expression(be.ns(df_g), C.SCORE, cp)})

        rows = []
        for a, b in cfg.calibration.grid:
            s_ab = s_g.assign(**{C.PD: miscalibrate(PandasNamespace(s_g), s_g[C.PD_CAL], a, b)})
            df_ab = be.assign(df_g, **{C.PD: miscalibrate(be.ns(df_g), be.ns(df_g).col(C.PD_CAL), a, b)})
            y = s_ab[c.label].to_numpy()
            if cfg.validate_full_gini:
                achieved = be.gini(df_ab, C.PD, c.label)
            else:  # Gini en la muestra, re-expresado en escala de la data completa
                achieved = stats.gini(y, s_ab[C.PD].to_numpy()) + self._sample_offset
            meta = {"replicate": r, "generator": self.generator.name, "target_gini": G,
                    "achieved_gini": achieved, "cal_a": a, "cal_b": b,
                    "gen_mode": gp.get("mode"), "gen_rho": gp.get("rho"), "gen_delta": gp.get("delta"),
                    "gen_mu": gp.get("mu"),
                    "corr_with_real": float(np.corrcoef(s_ab[C.ANCHOR], s_ab[C.SCORE])[0, 1]),
                    **measured_calibration(s_ab[C.PD].to_numpy(), y)}
            rows += self.persp.evaluate(df_ab, s_ab, EvalContext(be, c, C.PD, meta))
        return rows

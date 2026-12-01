"""Pruebas: sanidad en G_real y paridad pandas vs PySpark.

    python -m pytest tests -q          (Spark se omite si no está instalado)
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gini_value import (CalibrationConfig, SimulationConfig, ValuationConfig, build_origination_simulator,
                        get_backend)
from gini_value import reporting as R
from gini_value.data import make_synthetic_booked

CFG = SimulationConfig(gini_deltas=(-0.05, 0.0, 0.05), n_replicates=2,
                       calibration=CalibrationConfig(grid=((0.0, 1.0), (0.2, 1.0))))


@pytest.fixture(scope="module")
def data():
    return make_synthetic_booked(n=30_000, seed=3)


def _run(backend, df, kind="one_period"):
    sim = build_origination_simulator(backend, sim_cfg=CFG, valuation_cfg=ValuationConfig(kind=kind))
    return R.add_deltas(sim.run(df))


@pytest.mark.parametrize("kind", ["one_period", "amortizing_npv"])
def test_pandas_sanity(data, kind):
    res = _run(get_backend("pandas"), data, kind)
    sim = res[~res.generator.isin(R.REF_GENERATORS)]
    # Gini logrado ≈ objetivo
    assert np.allclose(sim.achieved_gini, sim.target_gini, atol=0.002)
    # En G = G_real y calibración neutra, el sintético reproduce la referencia exactamente
    g0 = sim[np.isclose(sim.target_gini, sim.reference_gini) & (sim.cal_a == 0)]
    assert np.allclose(g0.d_profit, 0.0, atol=1e-6)
    # Mejor Gini con apetito de riesgo fijo y tasa fija ⇒ más volumen
    up = sim[(sim.target_gini > sim.reference_gini + 0.01) & (sim.cal_a == 0)
             & (sim.policy.str.startswith("fixed_risk")) & (sim.scenario == "fixed_rate")]
    assert (up.d_ead_approved > 0).all()


def test_spark_matches_pandas(data):
    pyspark = pytest.importorskip("pyspark")
    from pyspark.sql import SparkSession
    spark = SparkSession.builder.master("local[2]").config("spark.sql.shuffle.partitions", "4").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    rp = _run(get_backend("pandas"), data)
    rs = _run(get_backend("spark", spark=spark), spark.createDataFrame(data))
    key = ["generator", "policy", "scenario"]
    a = rp[rp.generator.isin(R.REF_GENERATORS)].set_index(key).sort_index()
    b = rs[rs.generator.isin(R.REF_GENERATORS)].set_index(key).sort_index()
    for m in ["profit", "n_approved", "ead_approved", "loss", "avg_rate"]:
        assert np.allclose(a[m], b[m], rtol=1e-6), m
    # el ruido usa hashes distintos por backend: se comparan distribuciones, no valores
    # (el Gini de Spark usa AUC con bins → difiere en ~1e-6; se agrupa por Δ objetivo)
    k = ["delta", "policy", "scenario"]
    f = lambda r: r[~r.generator.isin(R.REF_GENERATORS) & (r.cal_a == 0)].assign(
        delta=lambda d: (d.target_gini - d.reference_gini).round(3)).groupby(k).d_profit.mean()
    mp, ms = f(rp), f(rs)
    scale = rp[rp.generator == "reference"].profit.abs().mean()
    assert (np.abs(mp - ms) / scale < 0.05).all()
    spark.stop()

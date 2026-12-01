"""Ejemplo end-to-end con PySpark.  python examples/run_spark.py

En producción: lee tu tabla (spark.table("db.originacion_aprobados")), ajusta
ColumnMap y usa sample_fraction ~0.05–0.2 (la muestra solo se usa para ajustar
parámetros y cutoffs; los resultados se agregan sobre la data completa).
"""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pyspark.sql import SparkSession

from gini_value import (CalibrationConfig, ColumnMap, ElasticTakeUp, PricingConfig, SimulationConfig,
                        ValuationConfig, build_origination_simulator, get_backend)
from gini_value import reporting as R
from gini_value.data import make_synthetic_booked

logging.basicConfig(level=logging.INFO, format="%(message)s")
logging.getLogger("py4j").setLevel(logging.WARNING)

spark = (SparkSession.builder.master("local[*]").appName("gini_value")
         .config("spark.sql.shuffle.partitions", "8")
         .config("spark.sql.execution.arrow.pyspark.enabled", "true").getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

sdf = spark.createDataFrame(make_synthetic_booked(n=100_000, seed=1))

sim = build_origination_simulator(
    get_backend("spark", spark=spark),
    cols=ColumnMap(),
    sim_cfg=SimulationConfig(
        gini_deltas=(-0.10, -0.05, 0.0, 0.05, 0.10),
        n_replicates=3,
        sample_fraction=0.3,
        calibration=CalibrationConfig(grid=((0.0, 1.0), (0.3, 1.0))),
    ),
    pricing_cfg=PricingConfig(min_rate=0.08),
    valuation_cfg=ValuationConfig(kind="amortizing_npv"),
    take_up=ElasticTakeUp(beta_per_pp=0.05, cap=1.0),   # opcional: sensibilidad de demanda
)
res = R.add_deltas(sim.run(sdf))
out = Path(__file__).resolve().parent / "output"
out.mkdir(exist_ok=True)
res.to_csv(out / "results_spark.csv", index=False)
print("\nGini real:", round(sim.reference_gini, 4))
summ = R.summarize(res, metrics=["d_profit"]).query("cal_a == 0")
print(summ.round({"target_gini": 3, "achieved_gini_mean": 3, "d_profit_p5": 0, "d_profit_p50": 0,
                  "d_profit_p95": 0, "d_profit_mean": 0}).to_string(index=False))
spark.stop()

"""Ejemplo end-to-end con pandas.  python examples/run_pandas.py"""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gini_value import (CalibrationConfig, ColumnMap, PricingConfig, SimulationConfig, ValuationConfig,
                        build_origination_simulator, get_backend)
from gini_value import reporting as R
from gini_value.data import make_synthetic_booked

logging.basicConfig(level=logging.INFO, format="%(message)s")

df = make_synthetic_booked(n=100_000, seed=1)

sim = build_origination_simulator(
    get_backend("pandas"),
    cols=ColumnMap(),  # ajusta a los nombres de tu tabla
    sim_cfg=SimulationConfig(
        gini_deltas=(-0.10, -0.05, -0.025, 0.0, 0.025, 0.05, 0.10),
        n_replicates=10,
        calibration=CalibrationConfig(grid=((0.0, 1.0), (0.3, 1.0), (-0.3, 1.0), (0.0, 0.8))),
    ),
    pricing_cfg=PricingConfig(lgd="lgd", funding_rate=0.06, opex_rate=0.05, capital_ratio=0.10,
                              hurdle_rate=0.15, min_rate=0.08, max_rate=None),
    valuation_cfg=ValuationConfig(kind="one_period"),
)
res = sim.run(df)
res = R.add_deltas(res)

out = Path(__file__).resolve().parent / "output"
out.mkdir(exist_ok=True)
res.to_csv(out / "results_pandas.csv", index=False)
summ = R.summarize(res)
summ.to_csv(out / "summary_pandas.csv", index=False)
R.plot_curves(summ, "d_profit", str(out / "curves_d_profit.png"))
R.plot_curves(summ, "d_ead_approved", str(out / "curves_d_ead.png"))
print("\nGini real:", round(sim.reference_gini, 4))
print("\nValor por punto de Gini (Δ utilidad):\n", R.value_per_gini_point(res).round(1).to_string(index=False))
dec = R.decompose(res)
print("\nDescomposición (mediana, calibración neutra):\n",
      dec[(dec.cal_a == 0) & (dec.cal_b == 1)].groupby(["policy", "target_gini"])
      [["selection_effect", "price_effect", "total_effect"]].median().round(0).to_string())

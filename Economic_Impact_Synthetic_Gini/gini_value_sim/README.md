# gini_value — impacto económico del Gini y la calibración

Simulación Monte Carlo de **scores sintéticos con Gini objetivo** sobre las etiquetas reales de la
cartera aprobada, para traducir ΔGini / Δcalibración en Δventa y Δrentabilidad.
Backends intercambiables: **pandas** y **PySpark** (misma lógica de negocio, escrita una sola vez).

## Instalación

```bash
pip install numpy scipy pandas matplotlib            # núcleo + pandas
pip install pyspark pyarrow "pandas<3"               # backend Spark (PySpark 4.x aún no soporta pandas 3)
```

## Uso mínimo

```python
from gini_value import build_origination_simulator, get_backend, ColumnMap, SimulationConfig
from gini_value import reporting as R

sim = build_origination_simulator(
    get_backend("pandas"),                       # o get_backend("spark", spark=spark)
    cols=ColumnMap(id="id_operacion", label="flag_default_12m", pd="pd_admision",
                   rate="tea_desembolso", ead="monto_desembolsado", lgd="lgd",
                   segment="producto", term_months="plazo", default_month="mes_default"),
    sim_cfg=SimulationConfig(gini_deltas=(-0.10, -0.05, 0, 0.05, 0.10), n_replicates=100),
)
res = R.add_deltas(sim.run(df))                  # df: pandas.DataFrame o pyspark DataFrame
summary = R.summarize(res)                       # p5 / p50 / p95 por Gini × calibración × política × escenario
slopes  = R.value_per_gini_point(res)            # valor de 1 pt de Gini alrededor del Gini real
decomp  = R.decompose(res)                       # efecto selección + efecto precio
```

Ejemplos completos: `examples/run_pandas.py`, `examples/run_spark.py`. Pruebas: `python -m pytest tests -q`.

## Arquitectura

```
gini_value/
├── config.py          # TODOS los parámetros (dataclasses): columnas, pricing, valuación, generador, calibración, MC
├── backends/
│   ├── base.py        # contrato Backend + Namespace de expresiones (col, exp, where, clip, map_values...)
│   ├── pandas_backend.py
│   └── spark_backend.py   # sin UDFs en el camino crítico; ruido por hash(id, réplica)
├── stats.py           # numpy: Gini, Platt (IRLS), bisección — corre en el driver sobre la muestra
├── generators.py      # registro de generadores: "anchored" (recomendado), "binormal"
├── calibration.py     # score → PD (Platt global / por segmento) + eje (a, b) de descalibración
├── pricing.py         # PricingEngine: FormulaPricingEngine | CallablePricingEngine (motor externo)
├── valuation.py       # "one_period" | "amortizing_npv"
├── takeup.py          # respuesta de demanda a la tasa (por defecto constante)
├── policies.py        # FixedApprovalRate (R1), FixedRiskAppetite (R2), ProfitMaximizing (R3)
├── perspectives/
│   ├── base.py        # contrato Perspective
│   ├── origination.py # implementada
│   └── portfolio.py   # interfaz + palancas definidas (stand-by)
├── simulation.py      # orquestador agnóstico a backend y perspectiva
└── reporting.py       # deltas, cuantiles, descomposición, pendiente, gráficos
```

**Idea clave del diseño:** la lógica se escribe con un `Namespace` (`ns.col("pd") * ns.value(cfg.lgd)`, `ns.where(...)`).
En pandas cada expresión es una `Series`; en Spark una `Column`. Agregar Polars = implementar
`PolarsNamespace` + `PolarsBackend` (expresiones `pl.col`), sin tocar el resto.

**Escala en Spark:** el ajuste de parámetros (bisección del Gini, Platt, cutoffs) se hace sobre una
muestra hash-determinista (`sample_fraction`) traída al driver; los resultados se agregan sobre la
data completa en **una sola pasada** (`agg`) por (réplica × Gini × calibración).

## Puntos de extensión

| Quiero… | Hago… |
|---|---|
| Usar el motor de pricing del banco | `CallablePricingEngine(PricingConfig(...), fn)` con `fn(ns, pd_expr, cfg)` |
| Cambiar la fórmula | Editar `PricingConfig` (escalares o nombres de columna) o heredar `PricingEngine` |
| Otro generador de scores | Subclase de `ScoreGenerator` + `@register_generator("nombre")` |
| Otra valuación | Subclase de `ValuationModel` + `@register_valuation("nombre")` |
| Sensibilizar demanda | `take_up=ElasticTakeUp(beta_per_pp=0.05, cap=1.0)` |
| Portafolio | Implementar `PortfolioPerspective.evaluate` y las palancas en `perspectives/portfolio.py` |
| Polars | Nuevo backend en `backends/` (ver contrato en `base.py`) |

## Referencias de diseño

- `reference`: modelo real **re-calibrado** con el mismo Platt y la misma muestra → los Δ son 0 exactos en G = G_real.
- `actual_model`: PD real tal cual (permite ver el efecto de la calibración del modelo vigente).
- Los resultados se miden siempre con el **default observado**; la PD sintética solo decide a quién aprobar y a qué tasa.

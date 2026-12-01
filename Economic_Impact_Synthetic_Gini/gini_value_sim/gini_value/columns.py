"""Nombres de columnas internas que el simulador agrega (prefijo gv_ para no chocar)."""

ANCHOR = "gv_z"          # score real llevado a escala normal
NOISE = "gv_eps"         # ε ~ N(0,1) reproducible por (id, réplica)
SCORE = "gv_score"       # score sintético
PD_CAL = "gv_pd_cal"     # PD sintética bien calibrada
PD = "gv_pd"             # PD sintética final (tras el eje de calibración a, b)
SPREAD = "gv_spread"     # spread comercial residual e_i = r0 − f(PD0)

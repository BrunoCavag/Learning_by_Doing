"""Respuesta de la demanda a la tasa (opcional, solo afecta al escenario REPRICED).

Por defecto (ConstantTakeUp) se cumple el supuesto "todo lo demás constante":
todos los aprobados aceptan la tasa recalculada. Ojo: con demanda fija, bajar
la tasa a los buenos clientes es pura pérdida de ingreso, así que el escenario 2
NO es una cota superior; puede subestimar el valor del repricing (no captura
la ganancia de volumen ni la selección adversa que evita).

ElasticTakeUp permite sensibilizar: w_i = exp(−β·Δr_i[pp]), recortado a [0, cap].
Con cap = 1 solo se modelan fugas por subidas de tasa (coherente con usar solo
aprobados históricos); cap > 1 aproxima volumen adicional de perfiles similares.
"""
from __future__ import annotations

from abc import ABC, abstractmethod


class TakeUpModel(ABC):
    @abstractmethod
    def weight(self, ns, new_rate, base_rate): ...


class ConstantTakeUp(TakeUpModel):
    def weight(self, ns, new_rate, base_rate):
        return 1.0


class ElasticTakeUp(TakeUpModel):
    def __init__(self, beta_per_pp: float = 0.05, cap: float = 1.0):
        self.beta, self.cap = beta_per_pp, cap

    def weight(self, ns, new_rate, base_rate):
        dpp = (new_rate - base_rate) * 100.0
        return ns.clip(ns.exp(-self.beta * dpp), 0.0, self.cap)

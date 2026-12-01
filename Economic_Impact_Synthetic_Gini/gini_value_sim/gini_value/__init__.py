"""gini_value — valor económico del Gini y la calibración vía scores sintéticos.

Uso mínimo:
    from gini_value import build_origination_simulator, get_backend
    sim = build_origination_simulator(get_backend("pandas"))
    results = sim.run(df)
"""
from typing import Optional, Sequence

from .backends import get_backend
from .config import (CalibrationConfig, ColumnMap, GeneratorConfig, PricingConfig, SimulationConfig,
                     ValuationConfig)
from .perspectives import OriginationPerspective, PortfolioPerspective
from .policies import FixedApprovalRate, FixedRiskAppetite, Policy, ProfitMaximizing
from .pricing import CallablePricingEngine, FormulaPricingEngine, PricingEngine, PricingScenario
from .simulation import Simulator
from .takeup import ConstantTakeUp, ElasticTakeUp, TakeUpModel
from .valuation import build_valuation

__version__ = "0.1.0"


def default_policies(approval_rate: float = 0.85) -> Sequence[Policy]:
    return [FixedApprovalRate(approval_rate),
            FixedRiskAppetite("expected_bad_rate", reference_approval_rate=approval_rate),
            ProfitMaximizing()]


def build_origination_simulator(backend, cols: ColumnMap = ColumnMap(),
                                sim_cfg: SimulationConfig = SimulationConfig(),
                                pricing_cfg: PricingConfig = PricingConfig(),
                                valuation_cfg: ValuationConfig = ValuationConfig(),
                                policies: Optional[Sequence[Policy]] = None,
                                pricing_engine: Optional[PricingEngine] = None,
                                scenarios=(PricingScenario.FIXED_RATE, PricingScenario.REPRICED),
                                take_up: Optional[TakeUpModel] = None) -> Simulator:
    engine = pricing_engine or FormulaPricingEngine(pricing_cfg)
    valuation = build_valuation(valuation_cfg, engine.cfg, cols)
    persp = OriginationPerspective(engine, valuation, policies or default_policies(), scenarios, take_up)
    return Simulator(backend, cols, persp, sim_cfg)


__all__ = ["get_backend", "build_origination_simulator", "default_policies", "Simulator",
           "ColumnMap", "PricingConfig", "ValuationConfig", "GeneratorConfig", "CalibrationConfig",
           "SimulationConfig", "FormulaPricingEngine", "CallablePricingEngine", "PricingEngine",
           "PricingScenario", "FixedApprovalRate", "FixedRiskAppetite", "ProfitMaximizing",
           "OriginationPerspective", "PortfolioPerspective", "TakeUpModel", "ConstantTakeUp", "ElasticTakeUp"]

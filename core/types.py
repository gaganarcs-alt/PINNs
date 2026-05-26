"""
Type definitions, enums, and data structures for the mechanistic scientific
inference framework.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable, Any, Tuple, Union, Protocol
from enum import Enum, auto
import torch
import numpy as np


# ---------------------------------------------------------------------------
# Scientific reasoning enums
# ---------------------------------------------------------------------------

class PropositionStatus(Enum):
    """Status of a scientific proposition within the belief system."""
    ACTIVE = auto()        # Currently under consideration
    FALSIFIED = auto()     # Rejected by evidence
    CONFIRMED = auto()     # Strong evidential support
    SUSPENDED = auto()     # Awaiting further evidence
    SUPERSEDED = auto()    # Replaced by better hypothesis


class EvidenceType(Enum):
    """Categories of scientific evidence."""
    EXPERIMENTAL = auto()
    RESIDUAL_DIAGNOSTIC = auto()
    IDENTIFIABILITY = auto()
    CAUSAL_INTERVENTION = auto()
    CROSS_VALIDATION = auto()
    PREDICTION = auto()


class FalsificationMode(Enum):
    """Modes by which a hypothesis may be falsified."""
    PREDICTION_MISMATCH = auto()
    RESIDUAL_STRUCTURE = auto()
    NONIDENTIFIABILITY = auto()
    CAUSAL_VIOLATION = auto()
    CONSISTENCY_FAILURE = auto()


class MechanismClass(Enum):
    """Classes of aggregation mechanisms."""
    PRIMARY_NUCLEATION = auto()
    SECONDARY_NUCLEATION = auto()
    ELONGATION = auto()
    FRAGMENTATION = auto()
    SATURATED_ELONGATION = auto()
    SURFACE_CATALYZED = auto()


# ---------------------------------------------------------------------------
# Tensor-compatible data structures
# ---------------------------------------------------------------------------

@dataclass
class ParameterBounds:
    """Bounds for a physical parameter, supporting uncertainty."""
    name: str
    lower: float
    upper: float
    prior_mean: Optional[float] = None
    prior_std: Optional[float] = None
    physical_unit: Optional[str] = None

    def contains(self, value: float) -> bool:
        return self.lower <= value <= self.upper


@dataclass
class ODESolution:
    """Container for ODE integration results."""
    times: torch.Tensor           # (T,)
    states: torch.Tensor          # (T, D) or (T,)
    parameters: Dict[str, torch.Tensor]
    mechanism_name: str
    noise_model: Optional[str] = None

    def to_numpy(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.times.detach().cpu().numpy(), self.states.detach().cpu().numpy()


@dataclass
class ExperimentalObservation:
    """A single experimental observation with full uncertainty structure."""
    time: float
    measurement: torch.Tensor
    std_dev: torch.Tensor                # Heteroscedastic noise
    detection_limit: Optional[float] = None  # For censored data
    is_censored: bool = False
    replicate_id: Optional[int] = None
    condition_id: Optional[str] = None
    instrument_precision: Optional[float] = None


@dataclass
class ResidualDiagnostic:
    """Structured residual analysis result."""
    residuals: torch.Tensor
    autocorrelation: torch.Tensor
    normality_statistic: float
    structure_score: float          # 0 = white noise, >0 = structured
    mechanistic_suggestions: List[MechanismClass] = field(default_factory=list)
    falsification_triggered: bool = False
    diagnostic_message: str = ""


@dataclass
class BeliefDistribution:
    """Probabilistic representation of belief in a proposition."""
    mean: float
    entropy: float
    credible_interval: Tuple[float, float]
    evidence_mass: float            # Total log-evidence accumulated


# ---------------------------------------------------------------------------
# Protocols (structural subtyping)
# ---------------------------------------------------------------------------

class MechanisticHypothesis(Protocol):
    """Protocol for any mechanistic hypothesis in the framework."""
    name: str
    parameters: Dict[str, ParameterBounds]

    def forward(self, t: torch.Tensor, state: torch.Tensor, 
                params: Dict[str, torch.Tensor]) -> torch.Tensor:
        ...

    def predict(self, t: torch.Tensor, 
                params: Dict[str, torch.Tensor]) -> ODESolution:
        ...


class ScientificModel(Protocol):
    """Protocol for any model participating in scientific reasoning."""
    def evidence_log_likelihood(self, data: List[ExperimentalObservation],
                                params: Dict[str, torch.Tensor]) -> torch.Tensor:
        ...

    def predict(self, t: torch.Tensor, params: Dict[str, torch.Tensor]) -> torch.Tensor:
        ...

"""
Probability module: probabilistic states, trajectories, mechanisms, and uncertainty propagation.

Treats uncertainty as foundational rather than modular — every computational
layer propagates and reports its uncertainty structure.
"""
from .state import ProbabilisticState
from .trajectory import ProbabilisticTrajectory
from .mechanism import MechanismUncertainty
from .propagation import UncertaintyPropagator

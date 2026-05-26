"""
Epistemology module: propositions, beliefs, evidence, falsification, and revision.

This module treats scientific reasoning as first-class operations on
propositions, evidence, and belief states rather than as side effects
of curve fitting.
"""
from .proposition import MechanisticProposition, ParameterProposition
from .belief_state import StructuredBeliefState
from .evidence import ExperimentalEvidence, ResidualEvidence, CausalEvidence
from .falsification import FalsificationEngine
from .revision import BayesianRevisionPolicy

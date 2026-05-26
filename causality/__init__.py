"""
Causality module: structural causal models, interventions, validation, and counterfactuals.

Provides formal causal reasoning capabilities for mechanistic claims,
ensuring that causal inferences are validated rather than assumed.
"""
from .structural_model import AggregationSCM
from .intervention import Intervention, DoIntervention, ParametricIntervention
from .validation import CausalValidator
from .counterfactual import CounterfactualEngine

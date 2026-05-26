"""
PINNs: Mechanistic Scientific Inference Framework

A publication-grade mechanistic scientific reasoning framework for
amyloid aggregation kinetics and biomarker inference.

This is NOT a standard PINN project. The framework functions as:
- A mechanistic scientific inference engine
- A falsifiable hypothesis reasoning system
- An uncertainty-aware computational epistemology framework

Core Philosophy:
1. Physics models are hypotheses, not ground truth.
2. Scientific reasoning requires propositions and evidence.
3. Residuals are symptoms, not direct biological explanations.
4. Uncertainty must be foundational, not modular.
5. Identifiability and falsifiability are central design constraints.
6. Experimental design and scientific discovery are closed-loop processes.

Modules:
- epistemology: Belief states, propositions, evidence, falsification
- physics: Competing mechanistic ODE hypotheses
- probability: Probabilistic states, trajectories, uncertainty propagation
- inference: Bayesian parameter estimation, identifiability analysis
- causality: Structural causal models, interventions, counterfactuals
- experiment: Active experiment design and analysis

Usage:
    from PINNs.run_scientific_discovery import run_scientific_discovery
    results = run_scientific_discovery()
"""

__version__ = "1.0.0"
__author__ = "Scientific Machine Learning Research Group"

from . import core
from . import epistemology
from . import physics
from . import probability
from . import inference
from . import causality
from . import experiment

"""
Inference module: Bayesian parameter estimation, neural encoders, and identifiability analysis.

Implements identifiability-aware optimization and hierarchical Bayesian
inference for amyloid aggregation kinetics.
"""
from .encoder import BiomarkerEncoder, ResidualEncoder
from .bayesian import HierarchicalBayesianInference, MAPInference
from .identifiability import ProfileLikelihoodAnalyzer, SensitivityAnalyzer

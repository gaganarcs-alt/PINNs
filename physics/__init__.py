"""
Physics module: competing mechanistic hypotheses for amyloid aggregation.

Implements the Knowles-Meisl-Terziév (KMT) model and extended variants,
with first-class model criticism and residual diagnostics.
"""
from .ode_family import AggregationODEFamily
from .knowles_meisl import KnowlesMeislModel
from .extended_km import ExtendedKMModel
from .criticism import AggregationModelCritic

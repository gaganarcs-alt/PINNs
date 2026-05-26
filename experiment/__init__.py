"""
Experiment module: closed-loop experiment design, execution simulation, and analysis.

Transforms the system from passive fitting into experiment-guided discovery
by recommending experiments that maximize expected information gain.
"""
from .design import InformationGainDesigner, SpaceFillingDesigner
from .execution import SimulatedExperimentExecutor
from .analysis import HierarchicalExperimentAnalysis

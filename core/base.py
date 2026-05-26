"""
Abstract base classes defining the interfaces for all framework components.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any, Tuple
import torch
import torch.nn as nn
from .types import (
    PropositionStatus, EvidenceType, FalsificationMode,
    ParameterBounds, ODESolution, ExperimentalObservation,
    ResidualDiagnostic, BeliefDistribution, MechanismClass
)


# ---------------------------------------------------------------------------
# Epistemology base
# ---------------------------------------------------------------------------

class Proposition(ABC):
    """
    Abstract base for scientific propositions.
    A proposition is a declarative statement about mechanism, causality,
    or parameter value that can be supported or undermined by evidence.
    """

    def __init__(self, statement: str, proposition_id: Optional[str] = None):
        self.statement = statement
        self.proposition_id = proposition_id or f"prop_{id(self)}"
        self.status = PropositionStatus.ACTIVE
        self.belief = BeliefDistribution(
            mean=0.5, entropy=1.0, credible_interval=(0.0, 1.0), evidence_mass=0.0
        )

    @abstractmethod
    def prior_log_prob(self) -> torch.Tensor:
        """Return log prior probability of this proposition."""
        pass

    @abstractmethod
    def likelihood(self, evidence: Any) -> torch.Tensor:
        """Compute likelihood of evidence under this proposition."""
        pass

    def is_falsifiable(self) -> bool:
        return self.status != PropositionStatus.SUPERSEDED


class BeliefState(ABC):
    """
    Abstract base for belief state managers.
    Maintains a structured representation of current scientific beliefs,
    their uncertainties, and interdependencies.
    """

    def __init__(self):
        self.propositions: Dict[str, Proposition] = {}
        self.evidence_history: List[Any] = []
        self.revision_log: List[Dict[str, Any]] = []

    @abstractmethod
    def add_proposition(self, proposition: Proposition) -> None:
        pass

    @abstractmethod
    def update_belief(self, proposition_id: str, 
                      evidence: Any) -> BeliefDistribution:
        pass

    @abstractmethod
    def get_consistent_worlds(self) -> List[Dict[str, Any]]:
        """Return possible worlds consistent with current beliefs."""
        pass


# ---------------------------------------------------------------------------
# Physics base
# ---------------------------------------------------------------------------

class ODEFamily(ABC, nn.Module):
    """
    Abstract base for families of ODE models representing competing
    mechanistic hypotheses about amyloid aggregation kinetics.
    """

    def __init__(self, name: str, state_dim: int, parameter_bounds: Dict[str, ParameterBounds]):
        super().__init__()
        self.mechanism_name = name
        self.state_dim = state_dim
        self.parameter_bounds = parameter_bounds  # Dict[str, ParameterBounds]

    @abstractmethod
    def forward(self, t: torch.Tensor, state: torch.Tensor,
                params: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Compute d(state)/dt at time t.

        Args:
            t: scalar time
            state: (state_dim,) current state vector
            params: dictionary of parameter tensors

        Returns:
            (state_dim,) time derivative
        """
        pass

    @abstractmethod
    def initial_state(self, total_protein: float,
                      params: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute initial state vector given total protein concentration."""
        pass

    def integrate(self, t_span: torch.Tensor, state0: torch.Tensor,
                  params: Dict[str, torch.Tensor],
                  method: str = "rk4") -> ODESolution:
        """
        Integrate the ODE from t_span[0] to t_span[-1].
        Default: 4th-order Runge-Kutta.
        """
        if method == "rk4":
            return self._rk4_integrate(t_span, state0, params)
        else:
            raise ValueError(f"Unknown integration method: {method}")

    def _rk4_integrate(self, t_span: torch.Tensor, state0: torch.Tensor,
                       params: Dict[str, torch.Tensor]) -> ODESolution:
        dt = t_span[1] - t_span[0]
        states = [state0]
        state = state0

        for i in range(1, len(t_span)):
            t = t_span[i - 1]
            k1 = self.forward(t, state, params)
            k2 = self.forward(t + dt / 2, state + dt * k1 / 2, params)
            k3 = self.forward(t + dt / 2, state + dt * k2 / 2, params)
            k4 = self.forward(t + dt, state + dt * k3, params)
            state = state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            states.append(state)

        return ODESolution(
            times=t_span,
            states=torch.stack(states),
            parameters=params,
            mechanism_name=self.mechanism_name
        )

    def get_default_params(self) -> Dict[str, torch.Tensor]:
        """Return default parameter values (midpoint of bounds)."""
        defaults = {}
        for name, bounds in self.parameter_bounds.items():
            if bounds.prior_mean is not None:
                defaults[name] = torch.tensor(bounds.prior_mean)
            else:
                defaults[name] = torch.tensor((bounds.lower + bounds.upper) / 2.0)
        return defaults


class ModelCritic(ABC):
    """
    Abstract base for model criticism engines.
    Evaluates whether a mechanistic hypothesis is consistent with data
    through residual diagnostics, prediction checks, and structural analysis.
    """

    @abstractmethod
    def diagnose_residuals(self, predictions: torch.Tensor,
                          observations: List[ExperimentalObservation]) -> ResidualDiagnostic:
        """
        Analyze residuals for structure that suggests mechanistic misspecification.
        """
        pass

    @abstractmethod
    def falsification_check(self, model: ODEFamily,
                            data: List[ExperimentalObservation],
                            params: Dict[str, torch.Tensor]) -> Tuple[bool, str]:
        """
        Determine if the model should be falsified given the data.
        Returns (is_falsified, reason).
        """
        pass

    @abstractmethod
    def suggest_alternative_mechanisms(self, 
                                       diagnostic: ResidualDiagnostic) -> List[MechanismClass]:
        """Given residual structure, suggest mechanistic alternatives."""
        pass


# ---------------------------------------------------------------------------
# Inference base
# ---------------------------------------------------------------------------

class BayesianInferenceEngine(ABC):
    """
    Abstract base for Bayesian parameter inference.
    Must support heteroscedastic noise, censored observations, and
    hierarchical experimental structures.
    """

    @abstractmethod
    def log_posterior(self, params: Dict[str, torch.Tensor],
                      model: ODEFamily,
                      data: List[ExperimentalObservation]) -> torch.Tensor:
        """Compute unnormalized log posterior."""
        pass

    @abstractmethod
    def sample_posterior(self, model: ODEFamily,
                         data: List[ExperimentalObservation],
                         num_samples: int = 1000) -> List[Dict[str, torch.Tensor]]:
        """Draw samples from the posterior distribution over parameters."""
        pass

    @abstractmethod
    def log_evidence(self, model: ODEFamily,
                     data: List[ExperimentalObservation]) -> torch.Tensor:
        """Estimate log model evidence for Bayesian model comparison."""
        pass


class IdentifiabilityAnalyzer(ABC):
    """
    Abstract base for identifiability analysis.
    Determines whether parameters can be uniquely estimated from data.
    """

    @abstractmethod
    def profile_likelihood(self, model: ODEFamily,
                           data: List[ExperimentalObservation],
                           param_name: str,
                           num_points: int = 50) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute profile likelihood for a single parameter."""
        pass

    @abstractmethod
    def sensitivity_matrix(self, model: ODEFamily,
                           params: Dict[str, torch.Tensor],
                           t_eval: torch.Tensor) -> torch.Tensor:
        """Compute parameter sensitivity matrix d(output)/d(params)."""
        pass

    @abstractmethod
    def check_structural_identifiability(self, model: ODEFamily) -> Dict[str, bool]:
        """Check structural identifiability via symbolic or numerical methods."""
        pass


# ---------------------------------------------------------------------------
# Experiment base
# ---------------------------------------------------------------------------

class ExperimentDesigner(ABC):
    """
    Abstract base for closed-loop experiment design.
    Recommends experiments that maximize expected information gain.
    """

    @abstractmethod
    def expected_information_gain(self, candidate_design: Dict[str, Any],
                                  current_belief: BeliefState,
                                  models: List[ODEFamily]) -> torch.Tensor:
        """Compute EIG for a candidate experimental design."""
        pass

    @abstractmethod
    def recommend_experiment(self, current_belief: BeliefState,
                             models: List[ODEFamily]) -> Dict[str, Any]:
        """Return optimal experimental conditions."""
        pass

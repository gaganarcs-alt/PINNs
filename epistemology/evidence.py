"""
Evidence types and their likelihood computations.
"""

import torch
from typing import Dict, List, Optional, Any
from PINNs.core.types import EvidenceType, ExperimentalObservation, ResidualDiagnostic


class Evidence:
    """Base class for all evidence in the framework."""

    def __init__(self, evidence_type: EvidenceType, source: str,
                 log_likelihood: Optional[torch.Tensor] = None):
        self.evidence_type = evidence_type
        self.source = source
        self.log_likelihood = log_likelihood
        self.timestamp: Optional[float] = None

    def weight(self) -> float:
        """Return evidential weight (higher = more reliable)."""
        return 1.0


class ExperimentalEvidence(Evidence):
    """
    Evidence derived from experimental observations.
    Encapsulates the full likelihood of data under a model.
    """

    def __init__(self, observations: List[ExperimentalObservation],
                 model_name: str,
                 log_likelihood: torch.Tensor,
                 heteroscedastic: bool = True):
        super().__init__(EvidenceType.EXPERIMENTAL, model_name, log_likelihood)
        self.observations = observations
        self.heteroscedastic = heteroscedastic
        self.n_obs = len(observations)

    def weight(self) -> float:
        # More observations = higher weight, but with diminishing returns
        return min(1.0, self.n_obs / 50.0)


class ResidualEvidence(Evidence):
    """
    Evidence derived from residual structure analysis.
    Structured residuals suggest mechanistic misspecification.
    """

    def __init__(self, diagnostic: ResidualDiagnostic,
                 model_name: str,
                 mechanism_score: float = 0.0):
        super().__init__(EvidenceType.RESIDUAL_DIAGNOSTIC, model_name)
        self.diagnostic = diagnostic
        self.mechanism_score = mechanism_score  # Score for/against mechanism

        # Compute log-likelihood from structure score
        # Lower structure score = better fit = higher likelihood
        self.log_likelihood = -torch.tensor(diagnostic.structure_score)

    def weight(self) -> float:
        # Strong residual structure is highly informative
        return min(1.0, self.diagnostic.structure_score)


class IdentifiabilityEvidence(Evidence):
    """
    Evidence about parameter identifiability.
    Non-identifiable parameters undermine mechanistic claims.
    """

    def __init__(self, param_name: str,
                 is_identifiable: bool,
                 profile_likelihood_width: float,
                 source: str = "identifiability_analysis"):
        super().__init__(EvidenceType.IDENTIFIABILITY, source)
        self.param_name = param_name
        self.is_identifiable = is_identifiable
        self.profile_likelihood_width = profile_likelihood_width

        # Narrow profile = identifiable = high likelihood for precise claims
        self.log_likelihood = torch.log(torch.tensor(
            1.0 / (1.0 + profile_likelihood_width)
        ))

    def weight(self) -> float:
        return 0.8 if self.is_identifiable else 0.3


class CausalEvidence(Evidence):
    """
    Evidence from causal interventions or counterfactual analyses.
    """

    def __init__(self, intervention_description: str,
                 predicted_outcome: torch.Tensor,
                 observed_outcome: torch.Tensor,
                 source: str = "causal_validation"):
        super().__init__(EvidenceType.CAUSAL_INTERVENTION, source)
        self.intervention_description = intervention_description
        self.predicted_outcome = predicted_outcome
        self.observed_outcome = observed_outcome

        # Log-likelihood based on prediction error
        mse = torch.mean((predicted_outcome - observed_outcome) ** 2)
        self.log_likelihood = -mse

    def weight(self) -> float:
        return 0.9  # Causal evidence is typically strong

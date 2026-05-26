"""
Scientific propositions about mechanisms, parameters, and causal claims.
"""

import torch
from typing import Dict, List, Optional, Any
from PINNs.core.base import Proposition
from PINNs.core.types import (
    PropositionStatus, BeliefDistribution, ParameterBounds, MechanismClass
)


class MechanisticProposition(Proposition):
    """
    A proposition asserting that a specific mechanistic class (e.g., secondary
    nucleation) is operative in the observed aggregation process.

    Example: "Secondary nucleation contributes significantly to fibril formation
    under the experimental conditions."
    """

    def __init__(self, statement: str, mechanism_class: MechanismClass,
                 proposition_id: Optional[str] = None,
                 prior_belief: float = 0.5):
        super().__init__(statement, proposition_id)
        self.mechanism_class = mechanism_class
        self.prior_belief = prior_belief
        self.belief = BeliefDistribution(
            mean=prior_belief,
            entropy=self._entropy_bernoulli(prior_belief),
            credible_interval=self._beta_ci(prior_belief, 2.0),
            evidence_mass=0.0
        )
        # Beta distribution parameters for conjugate updating
        self.alpha = 1.0 + prior_belief
        self.beta = 1.0 + (1.0 - prior_belief)

    @staticmethod
    def _entropy_bernoulli(p: float) -> float:
        if p <= 0 or p >= 1:
            return 0.0
        return -(p * torch.log(torch.tensor(p)) + 
                 (1 - p) * torch.log(torch.tensor(1 - p))).item()

    @staticmethod
    def _beta_ci(mean: float, concentration: float) -> tuple:
        # Rough credible interval for Beta distribution
        std = (mean * (1 - mean) / concentration) ** 0.5
        return (max(0.0, mean - 2 * std), min(1.0, mean + 2 * std))

    def prior_log_prob(self) -> torch.Tensor:
        """Log prior under Beta(α, β)."""
        from torch.distributions import Beta
        dist = Beta(self.alpha, self.beta)
        return dist.log_prob(torch.tensor(self.belief.mean))

    def likelihood(self, evidence: Any) -> torch.Tensor:
        """
        Compute likelihood of evidence.
        For mechanistic propositions, evidence is typically a diagnostic
        score indicating presence/absence of mechanism signatures.
        """
        if hasattr(evidence, 'mechanism_score'):
            score = evidence.mechanism_score  # Higher = more evidence for mechanism
            # Likelihood ratio: P(score | mechanism) / P(score | no mechanism)
            # Model as logit-normal
            p_mechanism = torch.sigmoid(torch.tensor(score))
            return torch.log(p_mechanism * self.belief.mean + 
                           (1 - p_mechanism) * (1 - self.belief.mean))
        return torch.tensor(0.0)

    def update_from_beta_evidence(self, successes: int, trials: int):
        """Conjugate Beta-Bernoulli update."""
        self.alpha += successes
        self.beta += (trials - successes)
        mean = self.alpha / (self.alpha + self.beta)
        self.belief = BeliefDistribution(
            mean=mean,
            entropy=self._entropy_bernoulli(mean),
            credible_interval=self._beta_ci(mean, self.alpha + self.beta),
            evidence_mass=self.belief.evidence_mass + torch.log(torch.tensor(
                self.alpha + self.beta)).item()
        )


class ParameterProposition(Proposition):
    """
    A proposition asserting that a physical parameter lies within a
    specific range, or exceeds/falls below a threshold.

    Example: "The secondary nucleation rate k₂ exceeds 10⁻⁴ M⁻¹s⁻¹."
    """

    def __init__(self, statement: str, param_name: str,
                 threshold: float, comparison: str = ">",
                 proposition_id: Optional[str] = None,
                 prior_mean: float = 0.5, prior_std: float = 0.3):
        super().__init__(statement, proposition_id)
        self.param_name = param_name
        self.threshold = threshold
        self.comparison = comparison
        self.prior_mean = prior_mean
        self.prior_std = prior_std
        self.belief = BeliefDistribution(
            mean=prior_mean,
            entropy=0.5,
            credible_interval=(max(0.0, prior_mean - 2 * prior_std),
                              min(1.0, prior_mean + 2 * prior_std)),
            evidence_mass=0.0
        )

    def prior_log_prob(self) -> torch.Tensor:
        return torch.log(torch.tensor(self.prior_mean))

    def likelihood(self, evidence: Any) -> torch.Tensor:
        """
        Evidence is typically a posterior sample or distribution over
        the parameter. Compute P(parameter satisfies condition | evidence).
        """
        if hasattr(evidence, 'param_samples'):
            samples = evidence.param_samples[self.param_name]
            if self.comparison == ">":
                prob = (samples > self.threshold).float().mean()
            elif self.comparison == "<":
                prob = (samples < self.threshold).float().mean()
            else:
                prob = torch.tensor(0.5)
            return torch.log(prob + 1e-8)
        return torch.tensor(0.0)

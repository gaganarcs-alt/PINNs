"""
Probabilistic state representations for aggregation kinetics.
"""

import torch
from typing import Dict, List, Optional, Tuple
from PINNs.core.types import ParameterBounds


class ProbabilisticState:
    """
    Represents a probability distribution over the state space of an
    aggregation model. Supports both parametric (Gaussian) and
    non-parametric (particle) representations.
    """

    def __init__(self, mean: torch.Tensor, covariance: Optional[torch.Tensor] = None,
                 particles: Optional[torch.Tensor] = None,
                 weights: Optional[torch.Tensor] = None):
        """
        Args:
            mean: (state_dim,) mean state vector
            covariance: (state_dim, state_dim) covariance matrix
            particles: (N, state_dim) particle ensemble
            weights: (N,) particle weights
        """
        self.mean = mean
        self.covariance = covariance
        self.particles = particles
        self.weights = weights

        if particles is not None and weights is None:
            self.weights = torch.ones(particles.shape[0]) / particles.shape[0]

    def entropy(self) -> torch.Tensor:
        """Compute differential entropy of the state distribution."""
        if self.covariance is not None:
            # Gaussian entropy: 0.5 * log(det(2πeΣ))
            d = self.mean.shape[0]
            sign, logdet = torch.slogdet(self.covariance + 1e-6 * torch.eye(d))
            return 0.5 * (d * (1 + torch.log(torch.tensor(2 * 3.14159265359))) + logdet)
        elif self.particles is not None:
            # Particle entropy approximation via kernel density
            return self._particle_entropy()
        return torch.tensor(0.0)

    def _particle_entropy(self) -> torch.Tensor:
        """Approximate entropy from particle ensemble using nearest-neighbor."""
        if self.particles is None or self.particles.shape[0] < 2:
            return torch.tensor(0.0)
        # Kozachenko-Leonenko estimator (simplified)
        N = self.particles.shape[0]
        # Use mean pairwise distance as proxy
        dists = torch.cdist(self.particles, self.particles)
        dists = dists + torch.eye(N) * 1e6  # Exclude self
        min_dists = torch.min(dists, dim=1)[0]
        return torch.log(min_dists.mean()) + torch.log(torch.tensor(N))

    def credible_interval(self, confidence: float = 0.95) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute marginal credible intervals for each state dimension."""
        if self.particles is not None:
            alpha = (1 - confidence) / 2
            lower = torch.quantile(self.particles, alpha, dim=0)
            upper = torch.quantile(self.particles, 1 - alpha, dim=0)
            return lower, upper
        elif self.covariance is not None:
            std = torch.sqrt(torch.diag(self.covariance))
            z = 1.96  # 95% approx
            return self.mean - z * std, self.mean + z * std
        return self.mean, self.mean

    def sample(self, n: int = 1) -> torch.Tensor:
        """Draw samples from the state distribution."""
        if self.particles is not None:
            idx = torch.multinomial(self.weights, n, replacement=True)
            return self.particles[idx]
        elif self.covariance is not None:
            return torch.distributions.MultivariateNormal(
                self.mean, self.covariance + 1e-4 * torch.eye(self.mean.shape[0])
            ).sample((n,))
        return self.mean.unsqueeze(0).repeat(n, 1)

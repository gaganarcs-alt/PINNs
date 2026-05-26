"""
Probabilistic trajectories for aggregation kinetics.
"""

import torch
from typing import List, Optional, Tuple
from PINNs.probability.state import ProbabilisticState


class ProbabilisticTrajectory:
    """
    A time-indexed sequence of probabilistic states.
    Represents the full uncertainty evolution of an aggregation process.
    """

    def __init__(self, times: torch.Tensor, states: List[ProbabilisticState]):
        self.times = times
        self.states = states
        self.n_times = len(times)

    def mean_trajectory(self) -> torch.Tensor:
        """Extract mean trajectory as (T, state_dim) tensor."""
        return torch.stack([s.mean for s in self.states])

    def covariance_trajectory(self) -> List[torch.Tensor]:
        """Extract covariance matrices."""
        return [s.covariance for s in self.states if s.covariance is not None]

    def entropy_trajectory(self) -> torch.Tensor:
        """Entropy at each time point."""
        return torch.stack([s.entropy() for s in self.states])

    def credible_envelope(self, confidence: float = 0.95) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute upper and lower credible envelopes across all time points.
        Returns (lower_envelope, upper_envelope) each of shape (T, state_dim).
        """
        lowers, uppers = [], []
        for state in self.states:
            l, u = state.credible_interval(confidence)
            lowers.append(l)
            uppers.append(u)
        return torch.stack(lowers), torch.stack(uppers)

    def sample_trajectories(self, n_samples: int = 100) -> torch.Tensor:
        """
        Sample full trajectories from the probabilistic representation.
        Returns (n_samples, T, state_dim) tensor.
        """
        samples = []
        for state in self.states:
            samples.append(state.sample(n_samples))
        # samples: List of (n_samples, state_dim)
        return torch.stack(samples, dim=1)  # (n_samples, T, state_dim)

    def trajectory_uncertainty(self) -> torch.Tensor:
        """
        Compute total trajectory uncertainty as integrated entropy.
        """
        entropies = self.entropy_trajectory()
        dt = self.times[1:] - self.times[:-1]
        # Trapezoidal integration
        return torch.sum(0.5 * (entropies[:-1] + entropies[1:]) * dt)

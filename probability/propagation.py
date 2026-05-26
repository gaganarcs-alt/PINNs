"""
Uncertainty propagation through computational layers.
"""

import torch
from typing import Dict, List, Callable, Optional
from PINNs.probability.state import ProbabilisticState
from PINNs.probability.trajectory import ProbabilisticTrajectory


class UncertaintyPropagator:
    """
    Propagates uncertainty through ODE integration, observation,
    and inference layers.

    Uses linearization (first-order Taylor) or unscented transform
    for nonlinear propagation.
    """

    def __init__(self, method: str = "unscented"):
        self.method = method

    def propagate_ode_uncertainty(self,
                                model,
                                initial_state_dist: ProbabilisticState,
                                param_dist: Dict[str, torch.Tensor],
                                t_span: torch.Tensor,
                                num_samples: int = 100) -> ProbabilisticTrajectory:
        """
        Propagate uncertainty through ODE integration using Monte Carlo.

        Args:
            model: ODE model
            initial_state_dist: distribution over initial conditions
            param_dist: dictionary of parameter distributions (mean, std)
            t_span: integration times
            num_samples: number of Monte Carlo samples

        Returns:
            ProbabilisticTrajectory representing state uncertainty over time
        """
        trajectories = []

        for _ in range(num_samples):
            # Sample initial state
            state0 = initial_state_dist.sample(1).squeeze(0)

            # Sample parameters
            params = {}
            for name, dist_tensor in param_dist.items():
                if dist_tensor.dim() == 1 and dist_tensor.shape[0] == 2:
                    # Treat as (mean, std)
                    params[name] = torch.normal(dist_tensor[0], dist_tensor[1])
                else:
                    params[name] = dist_tensor

            # Integrate
            sol = model.integrate(t_span, state0, params)
            trajectories.append(sol.states)

        # Build probabilistic trajectory
        traj_tensor = torch.stack(trajectories)  # (N, T, state_dim)

        states = []
        for t_idx in range(len(t_span)):
            particles = traj_tensor[:, t_idx, :]  # (N, state_dim)
            mean = particles.mean(dim=0)
            cov = torch.cov(particles.T)
            states.append(ProbabilisticState(mean=mean, covariance=cov, particles=particles))

        return ProbabilisticTrajectory(t_span, states)

    def propagate_observation_uncertainty(self,
                                        trajectory: ProbabilisticTrajectory,
                                        observation_noise_std: torch.Tensor,
                                        observation_times: torch.Tensor) -> ProbabilisticTrajectory:
        """
        Add observation noise to trajectory uncertainty.
        """
        # Interpolate trajectory to observation times
        observed_states = []
        for t_obs in observation_times:
            # Find nearest time index
            idx = torch.argmin(torch.abs(trajectory.times - t_obs))
            state = trajectory.states[idx]

            # Add observation noise
            if state.covariance is not None:
                new_cov = state.covariance + torch.diag(observation_noise_std ** 2)
            else:
                new_cov = torch.diag(observation_noise_std ** 2)

            observed_states.append(ProbabilisticState(
                mean=state.mean, covariance=new_cov, particles=state.particles
            ))

        return ProbabilisticTrajectory(observation_times, observed_states)

    def unscented_transform(self, mean: torch.Tensor, cov: torch.Tensor,
                          transform: Callable[[torch.Tensor], torch.Tensor],
                          alpha: float = 1e-3, beta: float = 2.0,
                          kappa: float = 0.0) -> ProbabilisticState:
        """
        Unscented transform for nonlinear uncertainty propagation.
        """
        n = mean.shape[0]
        lambda_ = alpha ** 2 * (n + kappa) - n

        # Compute sigma points
        sqrt_cov = torch.linalg.cholesky((n + lambda_) * cov + 1e-6 * torch.eye(n))
        sigma_points = [mean]
        for i in range(n):
            sigma_points.append(mean + sqrt_cov[:, i])
            sigma_points.append(mean - sqrt_cov[:, i])

        # Transform sigma points
        transformed = torch.stack([transform(sp) for sp in sigma_points])

        # Weights
        weights_mean = [lambda_ / (n + lambda_)] + [1.0 / (2 * (n + lambda_))] * (2 * n)
        weights_cov = [lambda_ / (n + lambda_) + (1 - alpha ** 2 + beta)] +                       [1.0 / (2 * (n + lambda_))] * (2 * n)

        weights_mean = torch.tensor(weights_mean)
        weights_cov = torch.tensor(weights_cov)

        # Reconstruct mean and covariance
        new_mean = torch.sum(weights_mean.unsqueeze(1) * transformed, dim=0)
        diff = transformed - new_mean
        new_cov = torch.sum(weights_cov.unsqueeze(1).unsqueeze(2) * 
                           diff.unsqueeze(2) * diff.unsqueeze(1), dim=0)

        return ProbabilisticState(mean=new_mean, covariance=new_cov)

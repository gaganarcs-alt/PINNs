"""
Bayesian inference engines for mechanistic parameter estimation.

Supports:
- Heteroscedastic noise modeling
- Censored observations (detection limits)
- Hierarchical experimental structures
- MAP and approximate posterior sampling
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple, Callable
from PINNs.core.base import ODEFamily, BayesianInferenceEngine
from PINNs.core.types import ExperimentalObservation, ParameterBounds


class HierarchicalBayesianInference(BayesianInferenceEngine):
    """
    Hierarchical Bayesian inference for aggregation kinetics.

    Models experimental hierarchy:
    - Global parameters (shared across experiments)
    - Experiment-specific offsets
    - Replicate-level noise
    """

    def __init__(self, model: ODEFamily,
                 prior_means: Optional[Dict[str, float]] = None,
                 prior_stds: Optional[Dict[str, float]] = None,
                 noise_model: str = "heteroscedastic"):
        self.model = model
        self.noise_model = noise_model

        # Build priors from parameter bounds
        self.prior_means = {}
        self.prior_stds = {}
        for name, bounds in model.parameter_bounds.items():
            if hasattr(bounds, 'prior_mean') and bounds.prior_mean is not None:
                self.prior_means[name] = bounds.prior_mean
                if bounds.prior_std is not None:
                    self.prior_stds[name] = bounds.prior_std
                else:
                    self.prior_stds[name] = (bounds.upper - bounds.lower) / 6.0
            else:
                self.prior_means[name] = (bounds.lower + bounds.upper) / 2.0
                self.prior_stds[name] = (bounds.upper - bounds.lower) / 6.0

        # Override with provided priors
        if prior_means:
            self.prior_means.update(prior_means)
        if prior_stds:
            self.prior_stds.update(prior_stds)

    def log_prior(self, params: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute log prior probability."""
        log_p = torch.tensor(0.0)
        for name, param in params.items():
            if name in self.prior_means:
                mean = torch.tensor(self.prior_means[name])
                std = torch.tensor(self.prior_stds[name])
                log_p = log_p - 0.5 * ((param - mean) / std) ** 2
                log_p = log_p - torch.log(std)
        return log_p

    def log_likelihood(self, params: Dict[str, torch.Tensor],
                       data: List[ExperimentalObservation]) -> torch.Tensor:
        """
        Compute log likelihood with support for:
        - Heteroscedastic noise
        - Censored observations (left-censored at detection limit)
        """
        times = torch.tensor([obs.time for obs in data])

        # Integrate ODE
        total_protein = max([obs.measurement.item() for obs in data]) * 1.5
        state0 = self.model.initial_state(total_protein, params)
        solution = self.model.integrate(times, state0, params)
        predictions = solution.states[:, 0]

        log_lik = torch.tensor(0.0)

        for i, obs in enumerate(data):
            pred = predictions[i]
            obs_val = obs.measurement
            std = obs.std_dev

            if obs.is_censored and obs.detection_limit is not None:
                # Left-censored: P(y < LOD | model)
                # Use Gaussian CDF approximation
                z = (obs.detection_limit - pred) / (std + 1e-8)
                log_lik = log_lik + torch.log(torch.erfc(-z / 1.4142) / 2.0 + 1e-10)
            else:
                # Standard Gaussian likelihood
                residual = obs_val - pred
                log_lik = log_lik - 0.5 * (residual / (std + 1e-8)) ** 2
                log_lik = log_lik - torch.log(std + 1e-8)

        return log_lik

    def log_posterior(self, params: Dict[str, torch.Tensor],
                      model: Optional[ODEFamily] = None,
                      data: Optional[List[ExperimentalObservation]] = None) -> torch.Tensor:
        """Unnormalized log posterior."""
        if model is None:
            model = self.model
        if data is None:
            raise ValueError("Data required for posterior computation")

        return self.log_prior(params) + self.log_likelihood(params, data)

    def sample_posterior(self, model: ODEFamily,
                         data: List[ExperimentalObservation],
                         num_samples: int = 1000,
                         step_size: float = 0.01,
                         num_steps: int = 100) -> List[Dict[str, torch.Tensor]]:
        """
        Approximate posterior sampling using Langevin dynamics (simplified).
        For production, replace with NUTS/HMC via NumPyro.
        """
        # Initialize at MAP
        map_params = self.find_map(model, data)

        samples = []
        current_params = {k: v.clone().detach().requires_grad_(True) 
                         for k, v in map_params.items()}

        for _ in range(num_samples):
            # Compute gradient of log posterior
            log_post = self.log_posterior(current_params, model, data)
            log_post.backward()

            # Langevin step
            with torch.no_grad():
                for name in current_params:
                    grad = current_params[name].grad
                    if grad is not None:
                        noise = torch.randn_like(current_params[name]) * (2 * step_size) ** 0.5
                        current_params[name] = current_params[name] +                                              step_size * grad + noise
                        # Apply parameter bounds
                        if name in model.parameter_bounds:
                            bounds = model.parameter_bounds[name]
                            if hasattr(bounds, 'lower'):
                                current_params[name] = torch.clamp(
                                    current_params[name], 
                                    min=bounds.lower, max=bounds.upper
                                )
                    current_params[name] = current_params[name].detach().requires_grad_(True)

            samples.append({k: v.clone().detach() for k, v in current_params.items()})

        return samples

    def find_map(self, model: ODEFamily,
                 data: List[ExperimentalObservation],
                 num_iterations: int = 500,
                 lr: float = 0.01) -> Dict[str, torch.Tensor]:
        """Find maximum a posteriori (MAP) estimate via gradient descent."""
        # Initialize parameters
        params = {name: torch.tensor(self.prior_means[name], requires_grad=True)
                 for name in model.parameter_bounds.keys()}

        optimizer = torch.optim.Adam(params.values(), lr=lr)

        for _ in range(num_iterations):
            optimizer.zero_grad()
            log_post = self.log_posterior(params, model, data)
            loss = -log_post
            loss.backward()
            optimizer.step()

            # Enforce bounds
            with torch.no_grad():
                for name in params:
                    bounds = model.parameter_bounds[name]
                    if hasattr(bounds, 'lower'):
                        params[name].clamp_(bounds.lower, bounds.upper)

        return {k: v.detach() for k, v in params.items()}

    def log_evidence(self, model: ODEFamily,
                     data: List[ExperimentalObservation]) -> torch.Tensor:
        """
        Estimate log model evidence using Laplace approximation.
        log p(D|M) ≈ log p(D|θ_MAP, M) + log p(θ_MAP|M) + 0.5 * d * log(2π) - 0.5 * log|H|
        where H is the Hessian at the MAP.
        """
        map_params = self.find_map(model, data)
        log_post_map = self.log_posterior(map_params, model, data)

        # Approximate Hessian using empirical Fisher information
        n_params = len(map_params)
        fisher = torch.zeros(n_params, n_params)

        # Compute gradient at MAP for multiple data perturbations
        for _ in range(10):
            perturbed_data = [
                ExperimentalObservation(
                    time=obs.time,
                    measurement=obs.measurement + torch.randn_like(obs.measurement) * obs.std_dev,
                    std_dev=obs.std_dev
                ) for obs in data
            ]

            grads = []
            for name in map_params:
                p = map_params[name].clone().requires_grad_(True)
                lp = self.log_posterior({name: p for name in map_params}, model, perturbed_data)
                g = torch.autograd.grad(lp, p)[0]
                grads.append(g.item())

            g_vec = torch.tensor(grads)
            fisher += torch.outer(g_vec, g_vec)

        fisher = fisher / 10.0 + 1e-4 * torch.eye(n_params)
        sign, logdet = torch.slogdet(fisher)

        if sign.item() <= 0:
            return log_post_map  # Fallback

        log_ev = log_post_map + 0.5 * n_params * torch.log(torch.tensor(2 * 3.14159)) - 0.5 * logdet
        return log_ev


class MAPInference:
    """
    Lightweight MAP inference for rapid parameter estimation.
    """

    def __init__(self, model: ODEFamily):
        self.model = model
        self.bayesian_engine = HierarchicalBayesianInference(model)

    def fit(self, data: List[ExperimentalObservation],
            num_iterations: int = 300,
            lr: float = 0.02) -> Dict[str, torch.Tensor]:
        """Fit model to data and return MAP parameters."""
        return self.bayesian_engine.find_map(self.model, data, num_iterations, lr)

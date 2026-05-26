"""
Experiment design for active learning and information maximization.

Recommends experimental conditions (time points, protein concentrations,
temperatures, inhibitors) that maximize expected information gain about
mechanistic hypotheses.
"""

import torch
from typing import Dict, List, Optional, Tuple, Any
from PINNs.core.base import ODEFamily, ExperimentDesigner, BeliefState
from PINNs.core.types import ExperimentalObservation, ParameterBounds
from PINNs.probability.mechanism import MechanismUncertainty


class InformationGainDesigner(ExperimentDesigner):
    """
    Experiment designer based on expected information gain (EIG).

    EIG = E_{y ~ p(y|design)}[KL(p(θ|y, design) || p(θ))]

    Approximated via mutual information between design and parameter posterior.
    """

    def __init__(self, models: List[ODEFamily],
                 parameter_priors: Optional[Dict[str, torch.Tensor]] = None,
                 noise_std: float = 0.05):
        self.models = models
        self.noise_std = noise_std
        self.mechanism_uncertainty = MechanismUncertainty(models)

        # Default parameter priors
        self.param_priors = {}
        for model in models:
            for name, bounds in model.parameter_bounds.items():
                if hasattr(bounds, 'prior_mean') and bounds.prior_mean is not None:
                    self.param_priors[name] = torch.tensor([
                        bounds.prior_mean,
                        bounds.prior_std if bounds.prior_std else (bounds.upper - bounds.lower) / 6.0
                    ])

    def expected_information_gain(self,
                                  candidate_design: Dict[str, Any],
                                  current_belief: Optional[BeliefState] = None,
                                  models: Optional[List[ODEFamily]] = None) -> torch.Tensor:
        """
        Compute expected information gain for a candidate experimental design.

        Args:
            candidate_design: dict with keys like 'times', 'protein_concentration',
                           'temperature', 'inhibitor_concentration'
            current_belief: current belief state (optional)
            models: list of competing models (optional)

        Returns:
            EIG scalar (higher = more informative)
        """
        if models is None:
            models = self.models

        # Extract design variables
        times = candidate_design.get("times", torch.linspace(0, 100, 20))
        protein_conc = candidate_design.get("protein_concentration", 1e-6)

        # Monte Carlo approximation of EIG
        n_samples = 20
        total_eig = torch.tensor(0.0)

        for model in models:
            # Sample parameters from prior
            for _ in range(n_samples):
                params = self._sample_params(model)

                # Simulate data under this parameter set
                state0 = model.initial_state(protein_conc, params)
                solution = model.integrate(times, state0, params)
                true_signal = solution.states[:, 0]

                # Add observation noise
                noisy_obs = true_signal + torch.randn_like(true_signal) * self.noise_std * true_signal

                # Compute posterior uncertainty after observing this data
                # Approximation: use inverse Fisher information
                posterior_precision = self._approximate_posterior_precision(model, times, params, noisy_obs)
                prior_precision = self._prior_precision(model)

                # Information gain ≈ log(det(posterior_precision)) - log(det(prior_precision))
                eig_sample = torch.log(posterior_precision + 1e-8) - torch.log(prior_precision + 1e-8)
                total_eig = total_eig + eig_sample

        return total_eig / (n_samples * len(models))

    def recommend_experiment(self,
                             current_belief: Optional[BeliefState] = None,
                             models: Optional[List[ODEFamily]] = None) -> Dict[str, Any]:
        """
        Recommend optimal experimental design by maximizing EIG.

        Uses grid search over design space (simplified; production would
        use Bayesian optimization).
        """
        if models is None:
            models = self.models

        best_design = None
        best_eig = torch.tensor(-1e10)

        # Grid search over time span and protein concentration
        time_spans = [
            torch.linspace(0, 50, 15),
            torch.linspace(0, 100, 20),
            torch.linspace(0, 200, 25),
            torch.linspace(50, 150, 15),
        ]
        protein_concs = [1e-7, 5e-7, 1e-6, 5e-6, 1e-5]

        for times in time_spans:
            for conc in protein_concs:
                design = {
                    "times": times,
                    "protein_concentration": conc,
                    "temperature": 37.0,
                    "inhibitor_concentration": 0.0
                }

                eig = self.expected_information_gain(design, current_belief, models)

                if eig > best_eig:
                    best_eig = eig
                    best_design = design

        return {
            "design": best_design,
            "expected_information_gain": best_eig.item(),
            "rationale": f"Maximizes parameter identifiability at concentration {best_design['protein_concentration']:.2e} M"
        }

    def _sample_params(self, model: ODEFamily) -> Dict[str, torch.Tensor]:
        """Sample parameters from priors."""
        params = {}
        for name, bounds in model.parameter_bounds.items():
            if name in self.param_priors:
                mean, std = self.param_priors[name]
                params[name] = torch.normal(mean, std)
            else:
                if hasattr(bounds, 'lower') and hasattr(bounds, 'upper'):
                    params[name] = torch.tensor(
                        (bounds.lower + bounds.upper) / 2.0
                    )
                else:
                    params[name] = torch.tensor(1.0)
        return params

    def _approximate_posterior_precision(self, model, times, params, obs):
        """Approximate posterior precision via sensitivity."""
        state0 = model.initial_state(1e-6, params)
        solution = model.integrate(times, state0, params)
        pred = solution.states[:, 0]

        # Compute Jacobian d(pred)/d(params)
        n_params = len(params)
        sensitivities = []
        for name in params:
            p = params[name].clone().requires_grad_(True)
            temp_params = params.copy()
            temp_params[name] = p

            sol = model.integrate(times, state0, temp_params)
            pred_p = sol.states[:, 0]

            sens = []
            for i in range(len(times)):
                if pred_p[i].requires_grad:
                    g = torch.autograd.grad(pred_p[i], p, retain_graph=True, allow_unused=True)[0]
                    sens.append(g.item() if g is not None else 0.0)
                else:
                    sens.append(0.0)
            sensitivities.append(torch.tensor(sens))

        J = torch.stack(sensitivities, dim=1)  # (T, n_params)
        # Fisher information ≈ J^T J / σ²
        fisher = J.T @ J / (self.noise_std ** 2 + 1e-8)
        precision = torch.trace(fisher)
        return precision

    def _prior_precision(self, model):
        """Approximate prior precision."""
        total_precision = torch.tensor(0.0)
        for name, bounds in model.parameter_bounds.items():
            if name in self.param_priors:
                std = self.param_priors[name][1]
                total_precision = total_precision + 1.0 / (std ** 2)
        return total_precision


class SpaceFillingDesigner(ExperimentDesigner):
    """
    Space-filling design for initial exploration when little is known.
    Uses Latin Hypercube Sampling principles.
    """

    def __init__(self, models: List[ODEFamily]):
        self.models = models

    def expected_information_gain(self, candidate_design, current_belief=None, models=None):
        # Space-filling: uniform coverage score
        times = candidate_design.get("times", torch.linspace(0, 100, 10))
        # Prefer designs with good temporal coverage
        coverage = (times[-1] - times[0]) / (len(times) + 1e-8)
        return torch.tensor(coverage)

    def recommend_experiment(self, current_belief=None, models=None):
        # Recommend diverse conditions
        return {
            "design": {
                "times": torch.linspace(0, 150, 25),
                "protein_concentration": 1e-6,
                "temperature": 37.0,
                "replicates": 3
            },
            "expected_information_gain": 1.0,
            "rationale": "Space-filling initial exploration"
        }

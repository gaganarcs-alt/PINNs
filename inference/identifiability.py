"""
Identifiability analysis for mechanistic parameters.

Determines whether parameters can be uniquely estimated from data,
a critical requirement for credible mechanistic claims.
"""

import torch
from typing import Dict, List, Tuple, Optional, Any
from PINNs.core.base import IdentifiabilityAnalyzer, ODEFamily
from PINNs.core.types import ExperimentalObservation


class ProfileLikelihoodAnalyzer(IdentifiabilityAnalyzer):
    """
    Profile likelihood analysis for practical identifiability.

    For each parameter, optimizes all other parameters while fixing
    the target parameter at grid values. A flat profile indicates
    non-identifiability.
    """

    def __init__(self, log_posterior_fn: Optional[callable] = None):
        self.log_posterior_fn = log_posterior_fn

    def profile_likelihood(self, model: ODEFamily,
                           data: List[ExperimentalObservation],
                           param_name: str,
                           num_points: int = 50) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute profile likelihood for a single parameter.

        Returns:
            param_values: (num_points,) grid of parameter values
            profile_log_lik: (num_points,) profile log-likelihood values
        """
        bounds = model.parameter_bounds[param_name]
        if hasattr(bounds, 'lower') and hasattr(bounds, 'upper'):
            lower, upper = bounds.lower, bounds.upper
        else:
            lower, upper = 1e-10, 1.0

        param_values = torch.logspace(torch.log10(torch.tensor(lower)),
                                      torch.log10(torch.tensor(upper)),
                                      num_points)

        profile_log_lik = []

        for val in param_values:
            # Optimize all other parameters with param_name fixed
            other_params = {name: torch.tensor(
                (bounds.lower + bounds.upper) / 2.0 if hasattr(bounds, 'lower') else 0.5,
                requires_grad=True
            ) for name, bounds in model.parameter_bounds.items() if name != param_name}

            # Quick optimization of other parameters
            if self.log_posterior_fn is not None:
                fixed_params = {param_name: val}
                fixed_params.update(other_params)

                optimizer = torch.optim.Adam(other_params.values(), lr=0.01)
                for _ in range(50):
                    optimizer.zero_grad()
                    lp = self.log_posterior_fn(fixed_params, model, data)
                    loss = -lp
                    loss.backward()
                    optimizer.step()

                fixed_params.update({k: v.detach() for k, v in other_params.items()})
                log_lik = self.log_posterior_fn(fixed_params, model, data).item()
            else:
                # Fallback: use default parameters for others
                log_lik = -1e6  # Very low likelihood

            profile_log_lik.append(log_lik)

        return param_values, torch.tensor(profile_log_lik)

    def sensitivity_matrix(self, model: ODEFamily,
                           params: Dict[str, torch.Tensor],
                           t_eval: torch.Tensor) -> torch.Tensor:
        """
        Compute parameter sensitivity matrix S_ij = dy_i / dθ_j.

        Returns:
            S: (n_times, n_params) sensitivity matrix
        """
        param_names = list(params.keys())
        n_params = len(param_names)
        n_times = len(t_eval)

        # Compute predictions
        total_protein = 1e-6  # Generic
        state0 = model.initial_state(total_protein, params)
        solution = model.integrate(t_eval, state0, params)
        y = solution.states[:, 0]  # Observable: fibril mass

        sensitivities = []

        for name in param_names:
            param = params[name]
            if param.requires_grad:
                # Compute dy/dparam using autograd
                grads = []
                for i in range(n_times):
                    if y[i].requires_grad:
                        grad = torch.autograd.grad(y[i], param, retain_graph=True, allow_unused=True)[0]
                        grads.append(grad.item() if grad is not None else 0.0)
                    else:
                        grads.append(0.0)
                sensitivities.append(torch.tensor(grads))
            else:
                # Numerical differentiation
                eps = 1e-4 * abs(param.item())
                perturbed_params = params.copy()
                perturbed_params[name] = param + eps

                sol_perturbed = model.integrate(t_eval, state0, perturbed_params)
                y_perturbed = sol_perturbed.states[:, 0]

                sens = (y_perturbed - y) / eps
                sensitivities.append(sens)

        return torch.stack(sensitivities, dim=1)  # (n_times, n_params)

    def check_structural_identifiability(self, model: ODEFamily) -> Dict[str, bool]:
        """
        Check structural identifiability via sensitivity analysis.

        A parameter is structurally identifiable if the sensitivity
        matrix has full column rank.
        """
        params = model.get_default_params()
        t_eval = torch.linspace(0, 100, 50)

        S = self.sensitivity_matrix(model, params, t_eval)

        # Compute singular values
        U, s, Vh = torch.linalg.svd(S)

        # Check rank: singular values above threshold
        threshold = 1e-6
        n_params = S.shape[1]

        results = {}
        for i, name in enumerate(params.keys()):
            # Parameter is identifiable if its corresponding singular value is large
            # and the column of S is not near-zero
            col_norm = torch.norm(S[:, i])
            results[name] = col_norm.item() > threshold and s[i].item() > threshold

        return results

    def practical_identifiability_report(self, model: ODEFamily,
                                        data: List[ExperimentalObservation]) -> Dict[str, Any]:
        """
        Comprehensive identifiability report combining structural and
        practical identifiability checks.
        """
        # Structural check
        structural = self.check_structural_identifiability(model)

        # Practical check via profile likelihood widths
        practical = {}
        for name in model.parameter_bounds.keys():
            values, profile = self.profile_likelihood(model, data, name, num_points=20)

            # Width of profile at log-likelihood threshold
            max_ll = profile.max()
            threshold = max_ll - 1.92  # 95% CI approx for 1 parameter

            above_threshold = profile > threshold
            if above_threshold.any():
                valid_values = values[above_threshold]
                width = (valid_values.max() / valid_values.min()).item()
                practical[name] = {
                    "identifiable": width < 100,  # Heuristic: < 2 orders of magnitude
                    "profile_width": width,
                    "confidence_interval": (valid_values.min().item(), valid_values.max().item())
                }
            else:
                practical[name] = {
                    "identifiable": False,
                    "profile_width": float('inf'),
                    "confidence_interval": None
                }

        return {
            "structural_identifiability": structural,
            "practical_identifiability": practical,
            "overall_assessment": {
                name: structural.get(name, False) and practical.get(name, {}).get("identifiable", False)
                for name in model.parameter_bounds.keys()
            }
        }


class SensitivityAnalyzer(IdentifiabilityAnalyzer):
    """
    Sensitivity-based identifiability analysis.
    """

    def profile_likelihood(self, model, data, param_name, num_points=50):
        analyzer = ProfileLikelihoodAnalyzer()
        return analyzer.profile_likelihood(model, data, param_name, num_points)

    def sensitivity_matrix(self, model, params, t_eval):
        analyzer = ProfileLikelihoodAnalyzer()
        return analyzer.sensitivity_matrix(model, params, t_eval)

    def check_structural_identifiability(self, model):
        analyzer = ProfileLikelihoodAnalyzer()
        return analyzer.check_structural_identifiability(model)

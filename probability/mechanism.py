"""
Uncertainty over competing mechanistic hypotheses.
"""

import torch
from typing import Dict, List, Optional
from PINNs.core.base import ODEFamily


class MechanismUncertainty:
    """
    Represents uncertainty over which mechanistic hypothesis is correct.
    Maintains a probability distribution over a set of competing ODE models.
    """

    def __init__(self, models: List[ODEFamily],
                 prior_weights: Optional[torch.Tensor] = None):
        self.models = models
        self.model_names = [m.mechanism_name for m in models]
        n = len(models)

        if prior_weights is None:
            self.log_weights = torch.log(torch.ones(n) / n)
        else:
            self.log_weights = torch.log(prior_weights / prior_weights.sum())

        self.evidence_history: List[torch.Tensor] = []

    def posterior_weights(self) -> torch.Tensor:
        """Return normalized posterior weights over models."""
        return torch.softmax(self.log_weights, dim=0)

    def update_from_evidence(self, log_likelihoods: torch.Tensor):
        """
        Update model weights given log-likelihoods for each model.

        Args:
            log_likelihoods: (n_models,) tensor of log p(data | model_i)
        """
        self.log_weights = self.log_weights + log_likelihoods
        self.evidence_history.append(log_likelihoods)

    def expected_model(self) -> ODEFamily:
        """Return the model with highest posterior weight."""
        weights = self.posterior_weights()
        idx = torch.argmax(weights).item()
        return self.models[idx]

    def model_entropy(self) -> torch.Tensor:
        """Entropy over model space (uncertainty about which model is correct)."""
        weights = self.posterior_weights()
        return -torch.sum(weights * torch.log(weights + 1e-10))

    def predictive_distribution(self, t: torch.Tensor,
                                param_samples: Dict[str, List[torch.Tensor]]) -> torch.Tensor:
        """
        Compute model-averaged predictive distribution.

        Args:
            t: evaluation times
            param_samples: parameter samples for each model

        Returns:
            Weighted mixture of model predictions.
        """
        weights = self.posterior_weights()
        predictions = []

        for i, model in enumerate(self.models):
            # Use mean parameters for prediction
            params = {k: torch.stack(v).mean(dim=0) 
                     for k, v in param_samples.get(model.mechanism_name, {}).items()}
            if not params:
                params = model.get_default_params()

            state0 = model.initial_state(1e-6, params)  # Generic total protein
            sol = model.integrate(t, state0, params)
            predictions.append(sol.states[:, 0])

        pred_tensor = torch.stack(predictions)  # (n_models, T)
        return torch.sum(weights.unsqueeze(1) * pred_tensor, dim=0)

    def bayes_factor(self, model_i: int, model_j: int) -> torch.Tensor:
        """Compute Bayes factor between two models."""
        return torch.exp(self.log_weights[model_i] - self.log_weights[model_j])

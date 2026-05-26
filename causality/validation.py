"""
Causal validation: testing whether causal claims are supported by data.
"""

import torch
from typing import Dict, List, Tuple, Optional, Any, Set
from PINNs.core.base import ODEFamily
from PINNs.core.types import ExperimentalObservation
from PINNs.causality.structural_model import AggregationSCM
from PINNs.causality.intervention import Intervention


class CausalValidator:
    """
    Validates causal claims through intervention analysis.

    A causal claim is valid if:
    1. The intervention is well-defined in the SCM
    2. The predicted effect matches the observed effect
    3. Alternative explanations are ruled out
    """

    def __init__(self, scm: AggregationSCM, model: ODEFamily):
        self.scm = scm
        self.model = model
        self.validation_history: List[Dict] = []

    def validate_intervention(self,
                              intervention: Intervention,
                              pre_data: List[ExperimentalObservation],
                              post_data: List[ExperimentalObservation],
                              params: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """
        Validate a causal intervention by comparing predicted and observed effects.

        Args:
            intervention: The intervention to validate
            pre_data: Observations before intervention
            post_data: Observations after intervention
            params: Current parameter estimates

        Returns:
            Validation report with causal support score
        """
        if not intervention.is_valid(self.scm):
            return {
                "valid": False,
                "reason": f"Intervention on {intervention.target_variable} is not valid",
                "causal_support": 0.0
            }

        # Predict effect of intervention
        predicted_effect = self.predict_intervention_effect(intervention, params, pre_data)

        # Extract observed effect
        observed_pre = torch.stack([obs.measurement for obs in pre_data]).mean()
        observed_post = torch.stack([obs.measurement for obs in post_data]).mean()
        observed_effect = observed_post - observed_pre

        # Compare predicted vs observed
        prediction_error = torch.abs(predicted_effect - observed_effect)

        # Check if alternative mechanisms could explain the effect
        alternatives = self._generate_alternative_explanations(intervention, params)

        # Causal support: high if prediction matches and alternatives are unlikely
        if torch.abs(predicted_effect) > 1e-10:
            relative_error = prediction_error / torch.abs(predicted_effect)
            prediction_score = max(0.0, 1.0 - relative_error.item())
        else:
            prediction_score = 0.0 if torch.abs(observed_effect) > 1e-10 else 1.0

        alternative_score = 1.0 / (1.0 + len(alternatives))
        causal_support = prediction_score * alternative_score

        result = {
            "valid": True,
            "intervention": str(intervention),
            "predicted_effect": predicted_effect.item(),
            "observed_effect": observed_effect.item(),
            "prediction_error": prediction_error.item(),
            "prediction_score": prediction_score,
            "alternative_explanations": alternatives,
            "alternative_score": alternative_score,
            "causal_support": causal_support,
            "causal_claim_valid": causal_support > 0.7
        }

        self.validation_history.append(result)
        return result

    def predict_intervention_effect(self,
                                   intervention: Intervention,
                                   params: Dict[str, torch.Tensor],
                                   baseline_data: List[ExperimentalObservation]) -> torch.Tensor:
        """
        Predict the effect of an intervention on the observable.
        """
        # Baseline prediction
        times = torch.tensor([obs.time for obs in baseline_data])
        total_protein = max([obs.measurement.item() for obs in baseline_data]) * 1.5
        state0 = self.model.initial_state(total_protein, params)
        baseline_sol = self.model.integrate(times, state0, params)
        baseline_pred = baseline_sol.states[:, 0].mean()

        # Apply intervention to parameters
        modified_params = intervention.apply(self.scm, params)

        # Intervention prediction
        intervened_sol = self.model.integrate(times, state0, modified_params)
        intervened_pred = intervened_sol.states[:, 0].mean()

        return intervened_pred - baseline_pred

    def _generate_alternative_explanations(self,
                                           intervention: Intervention,
                                           params: Dict[str, torch.Tensor]) -> List[str]:
        """Generate alternative mechanistic explanations for an observed effect."""
        alternatives = []
        target = intervention.target_variable

        # Find variables that could produce similar effects
        for var in self.scm.variables:
            if var == target:
                continue
            descendants = self.scm.get_descendants(var)
            if "Y_obs" in descendants or "M_t" in descendants:
                alternatives.append(f"{var} could mediate the observed effect")

        return alternatives

    def backdoor_criterion(self, treatment: str, outcome: str) -> Tuple[bool, List[Set[str]]]:
        """
        Check if backdoor criterion is satisfied for causal identification.

        Returns:
            (satisfied, adjustment_sets)
        """
        # Simplified check: backdoor paths go through parents of treatment
        parents = self.scm.get_parents(treatment)

        # If we condition on all parents, backdoor paths are blocked
        adjustment_sets = [parents]

        # Check if any parent is a descendant of treatment (collider issue)
        valid_sets = []
        for adj_set in adjustment_sets:
            is_valid = True
            for var in adj_set:
                if treatment in self.scm.get_ancestors(var):
                    is_valid = False
                    break
            if is_valid:
                valid_sets.append(adj_set)

        return len(valid_sets) > 0, valid_sets

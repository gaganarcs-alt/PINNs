"""
Counterfactual reasoning for amyloid aggregation.

Given observed data and a causal model, answers "what would have happened
if" questions under alternative interventions.
"""

import torch
from typing import Dict, List, Optional
from PINNs.core.base import ODEFamily
from PINNs.core.types import ExperimentalObservation
from PINNs.causality.structural_model import AggregationSCM
from PINNs.causality.intervention import Intervention


class CounterfactualEngine:
    """
    Counterfactual reasoning engine.

    Implements the three steps of Pearl's counterfactual calculus:
    1. Abduction: infer exogenous variables from observations
    2. Action: modify the model with intervention
    3. Prediction: propagate to answer counterfactual query
    """

    def __init__(self, scm: AggregationSCM, model: ODEFamily):
        self.scm = scm
        self.model = model

    def abduction(self,
                  observations: List[ExperimentalObservation],
                  params: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Step 1: Abduction — infer exogenous noise from observed data.

        For each observation, compute the noise required to make the
        structural equation match the observation.
        """
        times = torch.tensor([obs.time for obs in observations])
        observed = torch.stack([obs.measurement for obs in observations])

        # Predictions under current model
        total_protein = observed.max().item() * 1.5
        state0 = self.model.initial_state(total_protein, params)
        solution = self.model.integrate(times, state0, params)
        predicted = solution.states[:, 0]

        # Infer noise as residual
        noise = observed - predicted

        exogenous = {
            "noise_Y_obs": noise,
            "inferred_state0": state0,
            "inferred_params": params
        }

        return exogenous

    def action(self,
               exogenous: Dict[str, torch.Tensor],
               intervention: Intervention) -> Dict[str, torch.Tensor]:
        """
        Step 2: Action — apply intervention to the model.
        """
        modified_params = intervention.apply(self.scm, exogenous["inferred_params"])

        modified_exogenous = exogenous.copy()
        modified_exogenous["inferred_params"] = modified_params

        return modified_exogenous

    def prediction(self,
                   modified_exogenous: Dict[str, torch.Tensor],
                   query_times: torch.Tensor) -> torch.Tensor:
        """
        Step 3: Prediction — compute counterfactual outcome.

        Uses the inferred noise from abduction with the modified parameters
        from action.
        """
        params = modified_exogenous["inferred_params"]
        state0 = modified_exogenous["inferred_state0"]
        noise = modified_exogenous["noise_Y_obs"]

        # Integrate with modified parameters
        solution = self.model.integrate(query_times, state0, params)
        predicted = solution.states[:, 0]

        # Add inferred noise (counterfactual: same noise, different parameters)
        # Interpolate noise to query times if needed
        if len(noise) == len(query_times):
            counterfactual = predicted + noise
        else:
            # Simple nearest-neighbor interpolation
            counterfactual = predicted + noise[:len(predicted)]

        return counterfactual

    def query(self,
              observations: List[ExperimentalObservation],
              intervention: Intervention,
              query_times: torch.Tensor,
              params: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Full counterfactual query: "What would Y have been if X had been x,
        given that we observed Y = y?"

        Returns:
            Dictionary with counterfactual predictions and comparison to factual.
        """
        # Step 1: Abduction
        exogenous = self.abduction(observations, params)

        # Step 2: Action
        modified = self.action(exogenous, intervention)

        # Step 3: Prediction
        counterfactual = self.prediction(modified, query_times)

        # Factual prediction (for comparison)
        factual = self.prediction(exogenous, query_times)

        return {
            "counterfactual": counterfactual,
            "factual": factual,
            "difference": counterfactual - factual,
            "intervention": str(intervention)
        }

    def batch_counterfactuals(self,
                              observations: List[ExperimentalObservation],
                              interventions: List[Intervention],
                              query_times: torch.Tensor,
                              params: Dict[str, torch.Tensor]) -> List[Dict]:
        """Run multiple counterfactual queries."""
        results = []
        for intervention in interventions:
            result = self.query(observations, intervention, query_times, params)
            results.append(result)
        return results

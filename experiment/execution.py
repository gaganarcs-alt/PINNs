"""
Experiment execution simulation.

Simulates the execution of designed experiments, including realistic
noise structures, censored observations, and instrument effects.
"""

import torch
from typing import Dict, List, Optional, Any
from PINNs.core.base import ODEFamily
from PINNs.core.types import ExperimentalObservation


class SimulatedExperimentExecutor:
    """
    Simulates experimental execution for testing the framework.

    Generates synthetic data from ground-truth models with realistic
    noise structures including:
    - Heteroscedastic noise (proportional to signal)
    - Detection limits (censoring)
    - Replicate variability
    - Instrument drift
    """

    def __init__(self,
                 ground_truth_model: ODEFamily,
                 ground_truth_params: Dict[str, torch.Tensor],
                 noise_model: str = "proportional",
                 detection_limit: Optional[float] = None,
                 seed: Optional[int] = None):
        self.ground_truth_model = ground_truth_model
        self.ground_truth_params = ground_truth_params
        self.noise_model = noise_model
        self.detection_limit = detection_limit

        if seed is not None:
            torch.manual_seed(seed)

    def execute(self,
                design: Dict[str, Any],
                num_replicates: int = 1) -> List[List[ExperimentalObservation]]:
        """
        Execute experimental design and return observations.

        Args:
            design: experimental design dict
            num_replicates: number of replicate experiments

        Returns:
            List of replicate observation lists
        """
        times = design.get("times", torch.linspace(0, 100, 20))
        protein_conc = design.get("protein_concentration", 1e-6)

        # Generate ground truth
        state0 = self.ground_truth_model.initial_state(protein_conc, self.ground_truth_params)
        solution = self.ground_truth_model.integrate(times, state0, self.ground_truth_params)
        true_signal = solution.states[:, 0]

        replicates = []
        for rep_id in range(num_replicates):
            observations = []
            for i, t in enumerate(times):
                true_val = true_signal[i]

                # Compute noise
                if self.noise_model == "proportional":
                    std = 0.05 * true_val + 1e-10  # 5% proportional + baseline
                elif self.noise_model == "constant":
                    std = torch.tensor(0.01)
                elif self.noise_model == "heteroscedastic":
                    std = 0.03 * true_val + 0.005
                else:
                    std = torch.tensor(0.05)

                # Add instrument drift (slowly varying bias)
                drift = 0.01 * torch.sin(torch.tensor(t * 0.1 + rep_id))

                # Add replicate variability
                rep_bias = torch.randn(1).item() * 0.02 * true_val

                # Generate noisy observation
                noise = torch.randn(1).item() * std
                observed_val = true_val + noise + drift + rep_bias

                # Check censoring
                is_censored = False
                if self.detection_limit is not None and observed_val < self.detection_limit:
                    is_censored = True
                    observed_val = torch.tensor(self.detection_limit)

                observations.append(ExperimentalObservation(
                    time=t.item(),
                    measurement=torch.tensor(observed_val),
                    std_dev=torch.tensor(std),
                    detection_limit=self.detection_limit,
                    is_censored=is_censored,
                    replicate_id=rep_id,
                    condition_id=f"conc_{protein_conc:.2e}"
                ))

            replicates.append(observations)

        return replicates

    def execute_intervention(self,
                            design: Dict[str, Any],
                            intervention_params: Dict[str, torch.Tensor],
                            num_replicates: int = 1) -> List[List[ExperimentalObservation]]:
        """
        Execute experiment with modified parameters (intervention).
        """
        original_params = self.ground_truth_params
        self.ground_truth_params = intervention_params

        result = self.execute(design, num_replicates)

        self.ground_truth_params = original_params
        return result

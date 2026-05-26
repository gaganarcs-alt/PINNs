"""
Hierarchical experiment analysis.

Analyzes data from multiple experiments, conditions, and replicates
with proper hierarchical modeling of uncertainty.
"""

import torch
from typing import Dict, List, Optional, Tuple
from PINNs.core.types import ExperimentalObservation


class HierarchicalExperimentAnalysis:
    """
    Hierarchical analysis of experimental data.

    Levels:
    - Level 1: Individual observations (measurement noise)
    - Level 2: Replicates within a condition (biological variability)
    - Level 3: Conditions/experiments (systematic differences)
    """

    def __init__(self):
        self.condition_effects: Dict[str, torch.Tensor] = {}
        self.replicate_effects: Dict[int, torch.Tensor] = {}

    def aggregate_observations(self,
                               observations: List[ExperimentalObservation]) -> Dict[str, List[ExperimentalObservation]]:
        """Group observations by condition and replicate."""
        by_condition: Dict[str, List[ExperimentalObservation]] = {}

        for obs in observations:
            cond = obs.condition_id or "default"
            if cond not in by_condition:
                by_condition[cond] = []
            by_condition[cond].append(obs)

        return by_condition

    def compute_summary_statistics(self,
                                   observations: List[ExperimentalObservation]) -> Dict[str, torch.Tensor]:
        """
        Compute hierarchical summary statistics.
        """
        by_condition = self.aggregate_observations(observations)

        # Within-condition statistics
        condition_means = {}
        condition_stds = {}

        for cond, obs_list in by_condition.items():
            measurements = torch.stack([obs.measurement for obs in obs_list])
            condition_means[cond] = measurements.mean()
            condition_stds[cond] = measurements.std()

        # Across-condition statistics
        all_means = torch.stack(list(condition_means.values()))
        global_mean = all_means.mean()
        between_condition_var = all_means.var()

        # Within-condition pooled variance
        pooled_var = torch.stack([
            condition_stds[c] ** 2 for c in condition_stds
        ]).mean()

        # Intraclass correlation coefficient (ICC)
        total_var = between_condition_var + pooled_var
        icc = between_condition_var / (total_var + 1e-8)

        return {
            "global_mean": global_mean,
            "between_condition_variance": between_condition_var,
            "within_condition_variance": pooled_var,
            "intraclass_correlation": icc,
            "condition_means": condition_means,
            "condition_std_errors": {c: condition_stds[c] / (len(by_condition[c]) ** 0.5) 
                                    for c in condition_stds}
        }

    def detect_outliers(self,
                        observations: List[ExperimentalObservation],
                        threshold: float = 3.0) -> List[int]:
        """
        Detect outlier observations using hierarchical residuals.
        """
        by_condition = self.aggregate_observations(observations)
        outliers = []

        for cond, obs_list in by_condition.items():
            measurements = torch.stack([obs.measurement for obs in obs_list])
            mean = measurements.mean()
            std = measurements.std()

            for i, obs in enumerate(obs_list):
                z_score = torch.abs((obs.measurement - mean) / (std + 1e-8))
                if z_score > threshold:
                    outliers.append(i)

        return outliers

    def estimate_reliability(self,
                            observations: List[ExperimentalObservation]) -> Dict[str, float]:
        """
        Estimate experimental reliability metrics.
        """
        stats = self.compute_summary_statistics(observations)

        # Reliability increases with more replicates and lower ICC
        n_conditions = len(stats["condition_means"])
        icc = stats["intraclass_correlation"].item()

        reliability = {
            "n_conditions": n_conditions,
            "intraclass_correlation": icc,
            "reliability_score": max(0.0, 1.0 - icc),  # Lower ICC = more reliable
            "precision": 1.0 / (1.0 + stats["within_condition_variance"].item()),
            "reproducibility": 1.0 / (1.0 + stats["between_condition_variance"].item())
        }

        return reliability

    def generate_report(self,
                       observations: List[ExperimentalObservation]) -> str:
        """Generate human-readable analysis report."""
        stats = self.compute_summary_statistics(observations)
        reliability = self.estimate_reliability(observations)
        outliers = self.detect_outliers(observations)

        lines = [
            "=== Hierarchical Experiment Analysis ===",
            f"Total observations: {len(observations)}",
            f"Conditions: {len(stats['condition_means'])}",
            f"Global mean: {stats['global_mean'].item():.4e}",
            f"Between-condition variance: {stats['between_condition_variance'].item():.4e}",
            f"Within-condition variance: {stats['within_condition_variance'].item():.4e}",
            f"Intraclass correlation: {stats['intraclass_correlation'].item():.3f}",
            f"Reliability score: {reliability['reliability_score']:.3f}",
            f"Outliers detected: {len(outliers)}",
            "",
            "Condition summaries:",
        ]

        for cond, mean in stats["condition_means"].items():
            se = stats["condition_std_errors"][cond]
            lines.append(f"  {cond}: mean={mean.item():.4e} ± {se.item():.4e}")

        return "\n".join(lines)

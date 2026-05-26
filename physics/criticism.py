"""
Model criticism for amyloid aggregation mechanisms.

Provides diagnostic tools to evaluate whether a physics model is
consistent with experimental data, and to suggest mechanistic
alternatives when misspecification is detected.
"""

import torch
from typing import Dict, List, Tuple, Optional, Any
from PINNs.core.base import ModelCritic, ODEFamily
from PINNs.core.types import (
    ExperimentalObservation, ResidualDiagnostic, MechanismClass
)
from PINNs.epistemology.falsification import FalsificationEngine


class AggregationModelCritic(ModelCritic):
    """
    Specialized model critic for amyloid aggregation kinetics.

    Capabilities:
    - Detects signature patterns in residuals that indicate specific mechanisms
    - Evaluates physical consistency (mass conservation, positivity)
    - Compares competing hypotheses using residual structure
    - Generates mechanistic suggestions from diagnostic patterns
    """

    def __init__(self,
                 residual_threshold: float = 0.3,
                 prediction_tolerance: float = 3.0,
                 identifiability_threshold: float = 10.0,
                 physical_constraint_tolerance: float = 1e-6):
        super().__init__()
        self.falsification_engine = FalsificationEngine(
            residual_threshold, prediction_tolerance, identifiability_threshold
        )
        self.physical_tol = physical_constraint_tolerance

    def diagnose_residuals(self, predictions: torch.Tensor,
                          observations: List[ExperimentalObservation]) -> ResidualDiagnostic:
        """Delegate to falsification engine for basic diagnostics."""
        return self.falsification_engine.diagnose_residuals(predictions, observations)

    def falsification_check(self, model: ODEFamily,
                            data: List[ExperimentalObservation],
                            params: Dict[str, torch.Tensor]) -> Tuple[bool, str]:
        """Delegate to falsification engine."""
        return self.falsification_engine.falsification_check(model, data, params)

    def suggest_alternative_mechanisms(self, 
                                       diagnostic: ResidualDiagnostic) -> List[str]:
        """Convert residual patterns into specific mechanistic hypotheses."""
        suggestions = []

        # Analyze autocorrelation pattern
        acorr = diagnostic.autocorrelation.item()
        if acorr > 0.4:
            suggestions.append("secondary_nucleation")
            suggestions.append("surface_catalyzed")
        elif acorr < -0.2:
            suggestions.append("saturated_elongation")
            suggestions.append("monomer_depletion_correction")

        # Analyze structure score
        if diagnostic.structure_score > 0.5:
            if "slow process" in diagnostic.diagnostic_message.lower():
                suggestions.append("fragmentation")
                suggestions.append("oligomer_intermediates")
            if "mixture" in diagnostic.diagnostic_message.lower():
                suggestions.append("multi_phase_aggregation")
                suggestions.append("heterogeneous_nucleation")

        # Check for specific temporal patterns (would need time-resolved analysis)
        if diagnostic.falsification_triggered and not suggestions:
            suggestions.append("extended_km_variant")

        return suggestions if suggestions else ["model_refinement_needed"]

    def physical_consistency_check(self, solution,
                                   total_protein: float) -> Tuple[bool, List[str]]:
        """
        Check that ODE solution respects physical constraints:
        1. Mass non-negativity
        2. Mass conservation (M <= P_total)
        3. Number non-negativity
        4. Monomer non-negativity
        """
        violations = []
        states = solution.states

        # Check mass non-negativity
        if torch.any(states[:, 0] < -self.physical_tol):
            violations.append("Fibril mass became negative")

        # Check mass conservation
        if torch.any(states[:, 0] > total_protein + self.physical_tol):
            violations.append("Fibril mass exceeds total protein")

        # Check number non-negativity
        if states.shape[1] > 1 and torch.any(states[:, 1] < -self.physical_tol):
            violations.append("Fibril number became negative")

        # Check monomer non-negativity
        monomer = total_protein - states[:, 0]
        if torch.any(monomer < -self.physical_tol):
            violations.append("Free monomer became negative")

        return len(violations) == 0, violations

    def compare_mechanisms(self,
                           models: List[ODEFamily],
                           data: List[ExperimentalObservation],
                           params_list: List[Dict[str, torch.Tensor]]) -> Dict[str, Any]:
        """
        Compare multiple competing mechanistic hypotheses using
        residual diagnostics and prediction quality.

        Returns a ranked comparison with falsification status.
        """
        results = []

        for model, params in zip(models, params_list):
            is_falsified, reason = self.falsification_check(model, data, params)

            # Compute predictions
            times = torch.tensor([obs.time for obs in data])
            pred_solution = model.integrate(times, model.initial_state(
                sum(obs.measurement.item() for obs in data[:1]) * 2, params), params)
            predictions = pred_solution.states[:, 0]

            # Residual diagnostics
            diag = self.diagnose_residuals(predictions, data)

            # Physical consistency
            phys_ok, phys_violations = self.physical_consistency_check(
                pred_solution, sum(obs.measurement.item() for obs in data[:1]) * 2
            )

            results.append({
                "model_name": model.mechanism_name,
                "falsified": is_falsified,
                "falsification_reason": reason,
                "residual_structure_score": diag.structure_score,
                "residual_autocorrelation": diag.autocorrelation.item(),
                "physical_consistency": phys_ok,
                "physical_violations": phys_violations,
                "suggested_alternatives": self.suggest_alternative_mechanisms(diag)
            })

        # Rank by residual structure score (lower is better)
        results.sort(key=lambda x: x["residual_structure_score"])

        return {
            "ranked_models": results,
            "best_model": results[0]["model_name"] if results else None,
            "all_falsified": all(r["falsified"] for r in results)
        }

    def mechanistic_signature_analysis(self, model: ODEFamily,
                                       data: List[ExperimentalObservation],
                                       params: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """
        Analyze data for signatures of specific mechanisms.

        Returns scores indicating presence of:
        - Secondary nucleation (sigmoidal kinetics)
        - Fragmentation (exponential-like late phase)
        - Saturation (plateau behavior)
        """
        times = torch.tensor([obs.time for obs in data])
        observed = torch.stack([obs.measurement for obs in data])

        # Compute numerical derivatives
        dt = times[1:] - times[:-1]
        dM_dt = (observed[1:] - observed[:-1]) / dt

        signatures = {
            "sigmoid_shape": 0.0,      # Secondary nucleation signature
            "late_exponential": 0.0,   # Fragmentation signature  
            "plateau": 0.0,          # Saturation signature
            "power_law": 0.0,        # Surface-catalyzed signature
        }

        if len(dM_dt) > 5:
            # Sigmoid detection: check for inflection point
            d2M_dt2 = (dM_dt[1:] - dM_dt[:-1]) / dt[1:]
            sign_changes = ((d2M_dt2[:-1] * d2M_dt2[1:]) < 0).sum().item()
            if sign_changes >= 1:
                signatures["sigmoid_shape"] = min(1.0, sign_changes * 0.5)

            # Late exponential: check if dM/dt ∝ M in late phase
            late_start = len(observed) // 2
            if late_start > 0:
                late_M = observed[late_start:]
                late_dM = dM_dt[late_start-1:]
                # Correlation between dM/dt and M
                if late_M.std() > 1e-10:
                    corr = torch.corrcoef(torch.stack([late_M, late_dM[:len(late_M)]]))[0, 1]
                    if not torch.isnan(corr):
                        signatures["late_exponential"] = max(0.0, corr.item())

            # Plateau: check if late phase derivative approaches zero
            late_dM_mean = dM_dt[-3:].mean().item()
            early_dM_mean = dM_dt[:3].mean().item()
            if early_dM_mean > 1e-10:
                plateau_ratio = abs(late_dM_mean / early_dM_mean)
                if plateau_ratio < 0.1:
                    signatures["plateau"] = 1.0 - plateau_ratio * 10.0

        return signatures

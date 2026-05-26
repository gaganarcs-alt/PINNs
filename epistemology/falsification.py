"""
Falsification engine: detects when mechanistic hypotheses are inconsistent
with evidence and triggers belief revision.
"""

import torch
from typing import Dict, List, Tuple, Optional, Any
from PINNs.core.base import ModelCritic, ODEFamily
from PINNs.core.types import (
    FalsificationMode, ExperimentalObservation, ResidualDiagnostic,
    PropositionStatus
)
from PINNs.epistemology.belief_state import StructuredBeliefState
from PINNs.epistemology.evidence import ResidualEvidence, IdentifiabilityEvidence


class FalsificationEngine(ModelCritic):
    """
    Implements falsification logic for mechanistic hypotheses.
    A hypothesis may be falsified by:
    1. Systematic prediction mismatch
    2. Structured residuals indicating misspecification
    3. Non-identifiability of key parameters
    4. Causal violation (intervention outcome mismatch)
    5. Internal consistency failure
    """

    def __init__(self,
                 residual_threshold: float = 0.3,
                 prediction_tolerance: float = 3.0,  # sigma
                 identifiability_threshold: float = 10.0):
        self.residual_threshold = residual_threshold
        self.prediction_tolerance = prediction_tolerance
        self.identifiability_threshold = identifiability_threshold
        self.falsification_history: List[Dict[str, Any]] = []

    def diagnose_residuals(self, predictions: torch.Tensor,
                          observations: List[ExperimentalObservation]) -> ResidualDiagnostic:
        """
        Analyze residuals for temporal structure, autocorrelation, and
        deviations from white noise.
        """
        # Extract observed values
        observed = torch.stack([obs.measurement for obs in observations])
        stds = torch.stack([obs.std_dev for obs in observations])

        residuals = (observed - predictions) / (stds + 1e-8)

        # Autocorrelation (lag-1)
        if len(residuals) > 1:
            r_lag = residuals[:-1]
            r_lead = residuals[1:]
            autocorr = torch.mean(r_lag * r_lead).item()
        else:
            autocorr = 0.0

        # Normality: crude Jarque-Bera-like statistic
        mean_r = torch.mean(residuals)
        std_r = torch.std(residuals)
        skewness = torch.mean(((residuals - mean_r) / (std_r + 1e-8)) ** 3).item()
        kurtosis = torch.mean(((residuals - mean_r) / (std_r + 1e-8)) ** 4).item()
        normality_stat = skewness ** 2 + (kurtosis - 3.0) ** 2 / 4.0

        # Structure score: combines autocorrelation and normality violation
        structure_score = abs(autocorr) + normality_stat / 10.0

        # Determine if residuals suggest specific mechanisms
        suggestions = []
        if autocorr > 0.2:
            suggestions.append("Possible unmodeled slow process or secondary nucleation")
        if normality_stat > 5.0:
            suggestions.append("Possible mixture of mechanisms or outliers")
        if structure_score > self.residual_threshold:
            suggestions.append("Strong evidence of model misspecification")

        return ResidualDiagnostic(
            residuals=residuals,
            autocorrelation=torch.tensor(autocorr),
            normality_statistic=normality_stat,
            structure_score=structure_score,
            mechanistic_suggestions=suggestions,
            falsification_triggered=structure_score > self.residual_threshold,
            diagnostic_message=f"Residual structure score: {structure_score:.3f}"
        )

    def falsification_check(self, model: ODEFamily,
                            data: List[ExperimentalObservation],
                            params: Dict[str, torch.Tensor]) -> Tuple[bool, str]:
        """
        Comprehensive falsification check combining multiple criteria.
        """
        reasons = []

        # 1. Prediction mismatch
        times = torch.tensor([obs.time for obs in data])
        predictions = model.predict(times, params).states.squeeze()
        observed = torch.stack([obs.measurement for obs in data])
        stds = torch.stack([obs.std_dev for obs in data])

        standardized_errors = torch.abs(observed - predictions) / (stds + 1e-8)
        mismatch_fraction = (standardized_errors > self.prediction_tolerance).float().mean()

        if mismatch_fraction > 0.2:
            reasons.append(f"Prediction mismatch: {mismatch_fraction:.1%} of points > {self.prediction_tolerance}σ")

        # 2. Residual structure
        diag = self.diagnose_residuals(predictions, data)
        if diag.falsification_triggered:
            reasons.append(f"Structured residuals: score={diag.structure_score:.3f}")

        # 3. Parameter boundary violations (implicit non-identifiability signal)
        for name, param in params.items():
            if name in model.parameter_bounds:
                bounds = model.parameter_bounds[name]
                if isinstance(bounds, dict):
                    # Handle if bounds stored differently
                    continue
                if hasattr(bounds, 'lower') and hasattr(bounds, 'upper'):
                    if param.item() < bounds.lower * 0.99 or param.item() > bounds.upper * 1.01:
                        reasons.append(f"Parameter {name} at boundary: {param.item():.4e}")

        is_falsified = len(reasons) > 0
        reason_str = "; ".join(reasons) if reasons else "No falsification criteria triggered"

        self.falsification_history.append({
            "model": model.mechanism_name,
            "falsified": is_falsified,
            "reasons": reasons,
            "params": {k: v.item() for k, v in params.items()}
        })

        return is_falsified, reason_str

    def suggest_alternative_mechanisms(self, 
                                       diagnostic: ResidualDiagnostic) -> List[str]:
        """Convert residual structure into mechanistic suggestions."""
        suggestions = []
        msg = diagnostic.diagnostic_message.lower()

        if "slow process" in msg or diagnostic.autocorrelation.item() > 0.3:
            suggestions.append("secondary_nucleation")
            suggestions.append("fragmentation")
        if "mixture" in msg:
            suggestions.append("multi_phase_aggregation")
        if diagnostic.structure_score > 0.5:
            suggestions.append("saturated_elongation")

        return suggestions if suggestions else ["extended_km_variant"]

    def apply_to_belief_state(self, model: ODEFamily,
                              data: List[ExperimentalObservation],
                              params: Dict[str, torch.Tensor],
                              belief_state: StructuredBeliefState) -> bool:
        """
        Run falsification check and update belief state accordingly.
        Returns True if the model's associated proposition was falsified.
        """
        is_falsified, reason = self.falsification_check(model, data, params)

        # Find proposition associated with this model
        target_prop = None
        for pid, prop in belief_state.propositions.items():
            if hasattr(prop, 'mechanism_class') and model.mechanism_name in pid:
                target_prop = prop
                break

        if target_prop and is_falsified:
            target_prop.status = PropositionStatus.FALSIFIED
            target_prop.belief.mean = 0.05
            belief_state._propagate_consistency(target_prop.proposition_id)

            # Generate residual evidence for competing hypotheses
            diag = self.diagnose_residuals(
                model.predict(torch.tensor([obs.time for obs in data]), params).states.squeeze(),
                data
            )
            residual_ev = ResidualEvidence(diag, model.mechanism_name)

            # Update competing propositions positively
            for pid, prop in belief_state.propositions.items():
                if prop.status == PropositionStatus.ACTIVE and pid != target_prop.proposition_id:
                    if hasattr(prop, 'update_from_beta_evidence'):
                        prop.update_from_beta_evidence(successes=1, trials=2)

        return is_falsified

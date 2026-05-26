#!/usr/bin/env python3
"""
run_scientific_discovery.py

Master script for the mechanistic scientific reasoning framework.

This script demonstrates the full closed-loop scientific discovery pipeline:
1. Initialize competing mechanistic hypotheses
2. Design initial experiments
3. Execute experiments (simulated)
4. Infer parameters with uncertainty quantification
5. Criticize models and check identifiability
6. Update beliefs based on evidence
7. Detect falsification events
8. Recommend next experiments
9. Perform causal validation
10. Generate counterfactual predictions

Usage:
    python run_scientific_discovery.py

The framework operates as a formal mechanistic scientific reasoning engine,
not merely a curve-fitting system.
"""

import torch
import numpy as np
from typing import Dict, List, Optional

# Core imports
from PINNs.core.types import (
    ExperimentalObservation, ParameterBounds, PropositionStatus, MechanismClass
)

# Epistemology imports
from PINNs.epistemology.proposition import MechanisticProposition, ParameterProposition
from PINNs.epistemology.belief_state import StructuredBeliefState
from PINNs.epistemology.evidence import ExperimentalEvidence, ResidualEvidence
from PINNs.epistemology.falsification import FalsificationEngine
from PINNs.epistemology.revision import BayesianRevisionPolicy

# Physics imports
from PINNs.physics.knowles_meisl import KnowlesMeislModel
from PINNs.physics.extended_km import ExtendedKMModel, SurfaceCatalyzedModel
from PINNs.physics.criticism import AggregationModelCritic

# Probability imports
from PINNs.probability.mechanism import MechanismUncertainty
from PINNs.probability.propagation import UncertaintyPropagator

# Inference imports
from PINNs.inference.bayesian import HierarchicalBayesianInference, MAPInference
from PINNs.inference.identifiability import ProfileLikelihoodAnalyzer

# Causality imports
from PINNs.causality.structural_model import AggregationSCM
from PINNs.causality.intervention import ParametricIntervention, MechanismIntervention
from PINNs.causality.validation import CausalValidator
from PINNs.causality.counterfactual import CounterfactualEngine

# Experiment imports
from PINNs.experiment.design import InformationGainDesigner, SpaceFillingDesigner
from PINNs.experiment.execution import SimulatedExperimentExecutor
from PINNs.experiment.analysis import HierarchicalExperimentAnalysis


def print_section(title: str):
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def run_scientific_discovery():
    """
    Execute the full mechanistic scientific discovery pipeline.
    """

    # =====================================================================
    # PHASE 0: Initialize Scientific Belief State
    # =====================================================================
    print_section("PHASE 0: Initialize Scientific Belief State")

    belief_state = StructuredBeliefState()

    # Register competing mechanistic hypotheses as propositions
    prop_primary = MechanisticProposition(
        "Primary nucleation is the dominant fibril formation mechanism",
        MechanismClass.PRIMARY_NUCLEATION,
        "prop_primary",
        prior_belief=0.6
    )
    prop_secondary = MechanisticProposition(
        "Secondary nucleation significantly contributes to fibril formation",
        MechanismClass.SECONDARY_NUCLEATION,
        "prop_secondary",
        prior_belief=0.5
    )
    prop_fragmentation = MechanisticProposition(
        "Fragmentation contributes to fibril multiplication",
        MechanismClass.FRAGMENTATION,
        "prop_fragmentation",
        prior_belief=0.3
    )

    belief_state.add_proposition(prop_primary)
    belief_state.add_proposition(prop_secondary)
    belief_state.add_proposition(prop_fragmentation)

    # Add conflicts: secondary and fragmentation are alternative explanations
    belief_state.add_conflict("prop_secondary", "prop_fragmentation")

    print(belief_state.summary())

    # =====================================================================
    # PHASE 1: Instantiate Competing Mechanistic Hypotheses
    # =====================================================================
    print_section("PHASE 1: Competing Mechanistic Hypotheses")

    # Model 1: Standard KMT with secondary nucleation
    model_km = KnowlesMeislModel(include_secondary=True)

    # Model 2: Extended KM with fragmentation
    model_ext = ExtendedKMModel(include_fragmentation=True, include_saturation=False)

    # Model 3: Surface-catalyzed model
    model_surf = SurfaceCatalyzedModel()

    models = [model_km, model_ext, model_surf]

    for model in models:
        print(f"  Model: {model.mechanism_name}")
        print(f"    Parameters: {list(model.parameter_bounds.keys())}")
        print(f"    State dim: {model.state_dim}")

    # =====================================================================
    # PHASE 2: Design Initial Experiment
    # =====================================================================
    print_section("PHASE 2: Experiment Design")

    designer = InformationGainDesigner(models)
    recommendation = designer.recommend_experiment()

    print(f"  Recommended design:")
    design = recommendation["design"]
    print(f"    Time points: {len(design['times'])} from {design['times'][0]:.1f} to {design['times'][-1]:.1f} h")
    print(f"    Protein concentration: {design['protein_concentration']:.2e} M")
    print(f"    Expected information gain: {recommendation['expected_information_gain']:.4f}")
    print(f"    Rationale: {recommendation['rationale']}")

    # =====================================================================
    # PHASE 3: Execute Experiment (Simulated)
    # =====================================================================
    print_section("PHASE 3: Execute Experiment (Simulated)")

    # Ground truth: Extended KM with fragmentation
    ground_truth_params = {
        "k_e": torch.tensor(5e3),
        "k_n": torch.tensor(1e-8),
        "n_c": torch.tensor(2.0),
        "k_2": torch.tensor(5e-8),
        "n_2": torch.tensor(1.0),
        "k_f": torch.tensor(1e-5),
    }

    executor = SimulatedExperimentExecutor(
        model_ext,
        ground_truth_params,
        noise_model="heteroscedastic",
        detection_limit=1e-10,
        seed=42
    )

    replicates = executor.execute(design, num_replicates=3)

    # Flatten observations
    all_observations = []
    for rep in replicates:
        all_observations.extend(rep)

    print(f"  Generated {len(all_observations)} observations across {len(replicates)} replicates")
    print(f"  Detection limit: {executor.detection_limit}")
    print(f"  Censored observations: {sum(1 for obs in all_observations if obs.is_censored)}")

    # =====================================================================
    # PHASE 4: Parameter Inference (MAP + Uncertainty)
    # =====================================================================
    print_section("PHASE 4: Parameter Inference")

    inferred_params = {}
    for model in models:
        print(f"\n  Fitting {model.mechanism_name}...")

        map_inference = MAPInference(model)
        try:
            params_map = map_inference.fit(all_observations, num_iterations=20, lr=0.02)
            inferred_params[model.mechanism_name] = params_map

            print(f"    MAP parameters:")
            for name, val in params_map.items():
                print(f"      {name}: {val.item():.4e}")

            # Compute log posterior
            bayesian_engine = HierarchicalBayesianInference(model)
            log_post = bayesian_engine.log_posterior(params_map, model, all_observations)
            print(f"    Log posterior: {log_post.item():.4f}")

        except Exception as e:
            print(f"    Inference failed: {e}")
            inferred_params[model.mechanism_name] = model.get_default_params()

    # =====================================================================
    # PHASE 5: Model Criticism and Falsification
    # =====================================================================
    print_section("PHASE 5: Model Criticism and Falsification")

    critic = AggregationModelCritic(
        residual_threshold=0.3,
        prediction_tolerance=2.5
    )

    falsification_results = []
    for model in models:
        params = inferred_params[model.mechanism_name]
        is_falsified, reason = critic.falsification_check(model, all_observations, params)

        print(f"\n  {model.mechanism_name}:")
        print(f"    Falsified: {is_falsified}")
        if is_falsified:
            print(f"    Reason: {reason}")

        # Residual diagnostics
        times = torch.tensor([obs.time for obs in all_observations])
        state0 = model.initial_state(1e-6, params)
        solution = model.integrate(times, state0, params)
        predictions = solution.states[:, 0]

        diag = critic.diagnose_residuals(predictions, all_observations)
        print(f"    Residual structure score: {diag.structure_score:.3f}")
        print(f"    Autocorrelation: {diag.autocorrelation.item():.3f}")

        if diag.mechanistic_suggestions:
            print(f"    Suggested mechanisms: {diag.mechanistic_suggestions}")

        falsification_results.append({
            "model": model.mechanism_name,
            "falsified": is_falsified,
            "reason": reason,
            "diagnostic": diag
        })

        # Update belief state with residual evidence
        if diag.structure_score > 0.1:
            residual_ev = ResidualEvidence(diag, model.mechanism_name)
            revisions = BayesianRevisionPolicy().revise(belief_state, residual_ev)
            print(f"    Belief revisions: {len(revisions)} propositions updated")

    # =====================================================================
    # PHASE 6: Identifiability Analysis
    # =====================================================================
    print_section("PHASE 6: Identifiability Analysis")

    identifiability = ProfileLikelihoodAnalyzer()

    for model in models:
        if model.mechanism_name not in inferred_params:
            continue

        print(f"\n  {model.mechanism_name}:")
        # Quick structural check only
        structural = identifiability.check_structural_identifiability(model)

        print(f"    Structural identifiability:")
        for param, identifiable in structural.items():
            status = "✓" if identifiable else "✗"
            print(f"      {status} {param}")

    # =====================================================================
    # PHASE 7: Mechanism Comparison and Belief Update
    # =====================================================================
    print_section("PHASE 7: Mechanism Comparison and Belief Update")

    # Compare all mechanisms
    params_list = [inferred_params[m.mechanism_name] for m in models]
    comparison = critic.compare_mechanisms(models, all_observations, params_list)

    print(f"  Ranked models:")
    for i, result in enumerate(comparison["ranked_models"]):
        status = "✗ FALSIFIED" if result["falsified"] else "✓ ACTIVE"
        print(f"    {i+1}. {result['model_name']} [{status}]")
        print(f"       Residual score: {result['residual_structure_score']:.3f}")
        if result["suggested_alternatives"]:
            print(f"       Suggestions: {result['suggested_alternatives']}")

    # Update mechanism uncertainty
    mechanism_uncertainty = MechanismUncertainty(models)
    log_liks = []
    for model in models:
        params = inferred_params[model.mechanism_name]
        bayesian_engine = HierarchicalBayesianInference(model)
        ll = bayesian_engine.log_likelihood(params, all_observations)
        log_liks.append(ll)

    mechanism_uncertainty.update_from_evidence(torch.stack(log_liks))
    weights = mechanism_uncertainty.posterior_weights()

    print(f"\n  Posterior model weights:")
    for i, model in enumerate(models):
        print(f"    {model.mechanism_name}: {weights[i].item():.3f}")

    print(f"  Model entropy: {mechanism_uncertainty.model_entropy().item():.3f} nats")

    # Update belief state with experimental evidence
    for i, model in enumerate(models):
        params = inferred_params[model.mechanism_name]
        bayesian_engine = HierarchicalBayesianInference(model)
        log_lik = bayesian_engine.log_likelihood(params, all_observations)

        exp_evidence = ExperimentalEvidence(
            all_observations, model.mechanism_name, log_lik
        )

        revisions = BayesianRevisionPolicy().revise(belief_state, exp_evidence)

    print(f"\n  Updated belief state:")
    print(belief_state.summary())

    # =====================================================================
    # PHASE 8: Causal Validation
    # =====================================================================
    print_section("PHASE 8: Causal Validation")

    # Build SCM for best model
    best_model = mechanism_uncertainty.expected_model()
    scm = AggregationSCM(best_model)
    validator = CausalValidator(scm, best_model)

    # Test causal claim: "Increasing k_e increases aggregation rate"
    intervention = ParametricIntervention(
        "k_e", operation="multiply", factor=2.0,
        description="Double elongation rate"
    )

    # Split data into pre/post for validation simulation
    mid_idx = len(all_observations) // 2
    pre_data = all_observations[:mid_idx]
    post_data = all_observations[mid_idx:]

    params_best = inferred_params[best_model.mechanism_name]
    causal_result = validator.validate_intervention(
        intervention, pre_data, post_data, params_best
    )

    print(f"  Causal claim: {intervention.description}")
    print(f"  Intervention: {intervention}")
    print(f"  Predicted effect: {causal_result['predicted_effect']:.4e}")
    print(f"  Observed effect: {causal_result['observed_effect']:.4e}")
    print(f"  Prediction score: {causal_result['prediction_score']:.3f}")
    print(f"  Causal support: {causal_result['causal_support']:.3f}")
    print(f"  Claim valid: {causal_result['causal_claim_valid']}")

    # =====================================================================
    # PHASE 9: Counterfactual Reasoning
    # =====================================================================
    print_section("PHASE 9: Counterfactual Reasoning")

    counterfactual_engine = CounterfactualEngine(scm, best_model)

    # Query: "What if we had inhibited secondary nucleation?"
    inhibition = MechanismIntervention(
        "secondary_nucleation", activate=False,
        description="Inhibit secondary nucleation"
    )

    query_times = torch.linspace(0, 150, 30)
    cf_result = counterfactual_engine.query(
        all_observations, inhibition, query_times, params_best
    )

    print(f"  Counterfactual query: {inhibition.description}")
    print(f"  Factual mean aggregation: {cf_result['factual'].mean().item():.4e}")
    print(f"  Counterfactual mean aggregation: {cf_result['counterfactual'].mean().item():.4e}")
    print(f"  Difference: {cf_result['difference'].mean().item():.4e}")

    # =====================================================================
    # PHASE 10: Recommend Next Experiment
    # =====================================================================
    print_section("PHASE 10: Next Experiment Recommendation")

    next_designer = InformationGainDesigner(models)
    next_recommendation = next_designer.recommend_experiment(
        current_belief=belief_state
    )

    print(f"  Next recommended experiment:")
    next_design = next_recommendation["design"]
    print(f"    Time points: {len(next_design['times'])} from {next_design['times'][0]:.1f} to {next_design['times'][-1]:.1f} h")
    print(f"    Protein concentration: {next_design['protein_concentration']:.2e} M")
    print(f"    Expected information gain: {next_recommendation['expected_information_gain']:.4f}")
    print(f"    Rationale: {next_recommendation['rationale']}")

    # =====================================================================
    # SUMMARY
    # =====================================================================
    print_section("DISCOVERY SUMMARY")

    print(f"  Active mechanisms (belief > 0.5):")
    for pid, prop in belief_state.propositions.items():
        if prop.belief.mean > 0.5:
            print(f"    ✓ {pid}: {prop.statement}")

    print(f"\n  Falsified mechanisms:")
    for pid, prop in belief_state.propositions.items():
        if prop.status == PropositionStatus.FALSIFIED:
            print(f"    ✗ {pid}: {prop.statement}")

    print(f"\n  Best model: {best_model.mechanism_name}")
    print(f"  Model confidence: {weights.max().item():.3f}")
    print(f"  Total belief revisions: {len(belief_state.revision_log)}")
    print(f"  Causal claims validated: {sum(1 for v in validator.validation_history if v.get('causal_claim_valid', False))}")

    print("\n" + "=" * 70)
    print("  Scientific discovery cycle complete.")
    print("  Framework ready for next iteration.")
    print("=" * 70)

    return {
        "belief_state": belief_state,
        "models": models,
        "inferred_params": inferred_params,
        "mechanism_uncertainty": mechanism_uncertainty,
        "best_model": best_model,
        "causal_results": validator.validation_history,
        "counterfactual_results": cf_result,
        "next_experiment": next_recommendation
    }


if __name__ == "__main__":
    results = run_scientific_discovery()

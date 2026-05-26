"""
Belief revision policies: how evidence updates belief states.
"""

import torch
from typing import Dict, List, Optional, Any
from PINNs.core.base import BeliefState
from PINNs.core.types import PropositionStatus
from PINNs.epistemology.belief_state import StructuredBeliefState
from PINNs.epistemology.evidence import Evidence


class RevisionPolicy:
    """Abstract base for belief revision strategies."""

    def revise(self, belief_state: StructuredBeliefState,
               evidence: Evidence) -> Dict[str, Any]:
        raise NotImplementedError


class BayesianRevisionPolicy(RevisionPolicy):
    """
    Standard Bayesian belief revision.
    Updates propositions using Bayes' theorem with proper handling of
    log probabilities and normalization.
    """

    def __init__(self, temperature: float = 1.0):
        self.temperature = temperature

    def revise(self, belief_state: StructuredBeliefState,
               evidence: Evidence) -> Dict[str, Any]:
        """
        Apply evidence to all active propositions in the belief state.
        Returns summary of revisions made.
        """
        revisions = {}

        for prop_id, prop in belief_state.propositions.items():
            if prop.status not in (PropositionStatus.ACTIVE, PropositionStatus.SUSPENDED):
                continue

            # Compute likelihood
            try:
                log_lik = prop.likelihood(evidence)
                if log_lik is None or torch.isnan(log_lik):
                    continue
            except Exception:
                continue

            # Weight by evidence reliability
            weight = evidence.weight()
            weighted_lik = log_lik * weight / self.temperature

            # Update belief
            old_mean = prop.belief.mean
            belief_state.update_belief(prop_id, evidence)
            new_mean = prop.belief.mean

            revisions[prop_id] = {
                "old_belief": old_mean,
                "new_belief": new_mean,
                "delta": new_mean - old_mean,
                "evidence_weight": weight
            }

        return revisions


class ConservativeRevisionPolicy(RevisionPolicy):
    """
    Conservative revision: requires strong evidence to shift beliefs.
    Useful when prior beliefs are well-established theoretically.
    """

    def __init__(self, threshold: float = 2.0):
        self.threshold = threshold  # Log-likelihood ratio threshold

    def revise(self, belief_state: StructuredBeliefState,
               evidence: Evidence) -> Dict[str, Any]:
        revisions = {}

        for prop_id, prop in belief_state.propositions.items():
            if prop.status not in (PropositionStatus.ACTIVE, PropositionStatus.SUSPENDED):
                continue

            log_lik = prop.likelihood(evidence)
            if log_lik is None:
                continue

            # Only revise if evidence is strong enough
            if log_lik > self.threshold or log_lik < -self.threshold:
                old_mean = prop.belief.mean
                belief_state.update_belief(prop_id, evidence)
                revisions[prop_id] = {
                    "old_belief": old_mean,
                    "new_belief": prop.belief.mean,
                    "delta": prop.belief.mean - old_mean,
                    "strong_evidence": True
                }

        return revisions

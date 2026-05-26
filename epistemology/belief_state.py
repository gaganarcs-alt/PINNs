"""
Structured belief state management for mechanistic scientific reasoning.
"""

import torch
from typing import Dict, List, Optional, Any, Set, Tuple
from PINNs.core.base import BeliefState, Proposition
from PINNs.core.types import PropositionStatus, BeliefDistribution


class StructuredBeliefState(BeliefState):
    """
    Maintains a coherent web of beliefs about mechanisms, parameters,
    and causal claims. Ensures logical consistency and tracks revision history.
    """

    def __init__(self):
        super().__init__()
        self.dependencies: Dict[str, Set[str]] = {}  # prop_id -> {dependent prop_ids}
        self.conflicts: Dict[str, Set[str]] = {}     # prop_id -> {conflicting prop_ids}
        self.mechanism_beliefs: Dict[str, float] = {}  # mechanism name -> belief strength

    def add_proposition(self, proposition: Proposition) -> None:
        self.propositions[proposition.proposition_id] = proposition
        self.dependencies[proposition.proposition_id] = set()
        self.conflicts[proposition.proposition_id] = set()

    def add_dependency(self, dependent_id: str, required_id: str):
        """Proposition 'dependent_id' requires 'required_id' to be true."""
        if dependent_id in self.dependencies:
            self.dependencies[dependent_id].add(required_id)

    def add_conflict(self, prop_id_1: str, prop_id_2: str):
        """Two propositions cannot both be true."""
        if prop_id_1 in self.conflicts:
            self.conflicts[prop_id_1].add(prop_id_2)
        if prop_id_2 in self.conflicts:
            self.conflicts[prop_id_2].add(prop_id_1)

    def update_belief(self, proposition_id: str, 
                      evidence: Any) -> BeliefDistribution:
        """
        Update a single proposition given evidence, then propagate
        consistency constraints to dependent and conflicting propositions.
        """
        if proposition_id not in self.propositions:
            raise ValueError(f"Unknown proposition: {proposition_id}")

        prop = self.propositions[proposition_id]
        old_belief = prop.belief

        # Bayesian update (delegated to proposition or revision policy)
        likelihood = prop.likelihood(evidence)
        prior = prop.prior_log_prob()

        # Simple log-posterior update (unnormalized)
        log_posterior = prior + likelihood

        # Convert back to probability (approximate)
        posterior_prob = torch.sigmoid(log_posterior).item()

        prop.belief = BeliefDistribution(
            mean=posterior_prob,
            entropy=old_belief.entropy * 0.9,  # Entropy decreases with evidence
            credible_interval=(max(0.0, posterior_prob - 0.2),
                              min(1.0, posterior_prob + 0.2)),
            evidence_mass=old_belief.evidence_mass + likelihood.item()
        )

        # Update status based on belief strength
        if posterior_prob < 0.1:
            prop.status = PropositionStatus.FALSIFIED
        elif posterior_prob > 0.9:
            prop.status = PropositionStatus.CONFIRMED

        # Propagate to dependents
        self._propagate_consistency(proposition_id)

        # Record revision
        self.revision_log.append({
            "proposition_id": proposition_id,
            "old_belief": old_belief.mean,
            "new_belief": posterior_prob,
            "evidence_type": type(evidence).__name__,
            "status": prop.status.name
        })

        self.evidence_history.append(evidence)
        return prop.belief

    def _propagate_consistency(self, updated_id: str):
        """Ensure logical consistency after a belief update."""
        updated_prop = self.propositions[updated_id]

        # If this proposition is falsified, dependent propositions are suspended
        if updated_prop.status == PropositionStatus.FALSIFIED:
            for dep_id in self.dependencies.get(updated_id, set()):
                dep = self.propositions[dep_id]
                if dep.status == PropositionStatus.CONFIRMED:
                    dep.status = PropositionStatus.SUSPENDED

        # If confirmed, conflicting propositions are falsified
        if updated_prop.status == PropositionStatus.CONFIRMED:
            for conf_id in self.conflicts.get(updated_id, set()):
                conf = self.propositions[conf_id]
                if conf.status != PropositionStatus.FALSIFIED:
                    conf.status = PropositionStatus.FALSIFIED
                    conf.belief = BeliefDistribution(
                        mean=0.05, entropy=0.2,
                        credible_interval=(0.0, 0.1),
                        evidence_mass=conf.belief.evidence_mass
                    )

    def get_consistent_worlds(self) -> List[Dict[str, Any]]:
        """
        Return a list of possible worlds (parameter configurations and
        active mechanisms) consistent with current beliefs.
        """
        worlds = []
        active_mechanisms = [
            p.mechanism_class.name for p in self.propositions.values()
            if hasattr(p, 'mechanism_class') and 
            p.status in (PropositionStatus.ACTIVE, PropositionStatus.CONFIRMED)
        ]

        if not active_mechanisms:
            active_mechanisms = ["UNKNOWN"]

        worlds.append({
            "active_mechanisms": active_mechanisms,
            "falsified_mechanisms": [
                p.mechanism_class.name for p in self.propositions.values()
                if hasattr(p, 'mechanism_class') and 
                p.status == PropositionStatus.FALSIFIED
            ],
            "belief_entropy": sum(p.belief.entropy for p in self.propositions.values()),
            "total_evidence_mass": sum(p.belief.evidence_mass for p in self.propositions.values())
        })
        return worlds

    def get_most_believed_hypothesis(self) -> Optional[Proposition]:
        """Return the proposition with highest belief mean."""
        if not self.propositions:
            return None
        return max(self.propositions.values(), key=lambda p: p.belief.mean)

    def summary(self) -> str:
        """Human-readable summary of current belief state."""
        lines = ["=== Belief State Summary ==="]
        for pid, prop in self.propositions.items():
            lines.append(f"  [{prop.status.name}] {pid}: belief={prop.belief.mean:.3f}, "
                        f"entropy={prop.belief.entropy:.3f}")
        lines.append(f"Total propositions: {len(self.propositions)}")
        lines.append(f"Revisions recorded: {len(self.revision_log)}")
        return "\n".join(lines)

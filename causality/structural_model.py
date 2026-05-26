"""
Structural Causal Models (SCM) for amyloid aggregation.

Represents the aggregation process as a directed acyclic graph of
causal relationships between mechanisms, parameters, and observations.
"""

import torch
from typing import Dict, List, Optional, Tuple, Set
from PINNs.core.base import ODEFamily


class AggregationSCM:
    """
    Structural Causal Model for amyloid aggregation kinetics.

    Variables:
    - Mechanism nodes: which physical processes are active
    - Parameter nodes: rate constants and exponents
    - State nodes: time-evolving concentrations
    - Observation nodes: experimental measurements

    Edges represent causal influence (not merely correlation).
    """

    def __init__(self, model: ODEFamily):
        self.model = model
        self.variables: Dict[str, Dict] = {}
        self.edges: Dict[str, Set[str]] = {}  # parent -> children
        self.noise_distributions: Dict[str, torch.distributions.Distribution] = {}

        self._build_graph()

    def _build_graph(self):
        """Construct causal graph from mechanistic model structure."""
        # Mechanism nodes
        self.variables["mechanism_primary_nucleation"] = {"type": "mechanism", "domain": {0, 1}}
        self.variables["mechanism_elongation"] = {"type": "mechanism", "domain": {0, 1}}

        if "k_2" in self.model.parameter_bounds:
            self.variables["mechanism_secondary_nucleation"] = {"type": "mechanism", "domain": {0, 1}}

        if "k_f" in self.model.parameter_bounds:
            self.variables["mechanism_fragmentation"] = {"type": "mechanism", "domain": {0, 1}}

        # Parameter nodes
        for name in self.model.parameter_bounds.keys():
            self.variables[name] = {"type": "parameter", "bounds": self.model.parameter_bounds[name]}

        # State nodes (time-indexed)
        self.variables["M_t"] = {"type": "state", "time_dependent": True}
        self.variables["N_t"] = {"type": "state", "time_dependent": True}
        self.variables["m_t"] = {"type": "state", "time_dependent": True}  # free monomer

        # Observation node
        self.variables["Y_obs"] = {"type": "observation", "noise": True}

        # Build edges
        self.edges = {
            "mechanism_primary_nucleation": {"k_n", "n_c", "N_t"},
            "mechanism_elongation": {"k_e", "M_t"},
            "k_n": {"N_t"},
            "n_c": {"N_t"},
            "k_e": {"M_t"},
            "N_t": {"M_t", "Y_obs"},
            "M_t": {"m_t", "Y_obs"},
            "m_t": {"N_t", "M_t"},
        }

        if "mechanism_secondary_nucleation" in self.variables:
            self.edges["mechanism_secondary_nucleation"] = {"k_2", "n_2", "N_t"}
            self.edges["k_2"] = {"N_t"}
            self.edges["n_2"] = {"N_t"}

        if "mechanism_fragmentation" in self.variables:
            self.edges["mechanism_fragmentation"] = {"k_f", "N_t"}
            self.edges["k_f"] = {"N_t"}

        # Add noise to observation
        self.noise_distributions["Y_obs"] = torch.distributions.Normal(0, 1)

    def get_parents(self, variable: str) -> Set[str]:
        """Return direct causes of a variable."""
        parents = set()
        for parent, children in self.edges.items():
            if variable in children:
                parents.add(parent)
        return parents

    def get_children(self, variable: str) -> Set[str]:
        """Return direct effects of a variable."""
        return self.edges.get(variable, set())

    def get_ancestors(self, variable: str) -> Set[str]:
        """Return all indirect causes."""
        ancestors = set()
        to_visit = [variable]
        while to_visit:
            current = to_visit.pop()
            parents = self.get_parents(current)
            for p in parents:
                if p not in ancestors:
                    ancestors.add(p)
                    to_visit.append(p)
        return ancestors

    def get_descendants(self, variable: str) -> Set[str]:
        """Return all indirect effects."""
        descendants = set()
        to_visit = [variable]
        while to_visit:
            current = to_visit.pop()
            children = self.get_children(current)
            for c in children:
                if c not in descendants:
                    descendants.add(c)
                    to_visit.append(c)
        return descendants

    def is_valid_intervention(self, variable: str) -> bool:
        """Check if variable can be intervened upon."""
        if variable not in self.variables:
            return False
        var_type = self.variables[variable]["type"]
        # Can intervene on mechanisms and parameters
        return var_type in ("mechanism", "parameter")

    def structural_equations(self, variables: Dict[str, torch.Tensor],
                            t: torch.Tensor,
                            params: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Evaluate structural equations given variable assignments.

        Returns updated variable values based on causal structure.
        """
        updated = variables.copy()

        # State evolution via ODE
        if "M_t" in variables and "N_t" in variables:
            state = torch.stack([variables["M_t"], variables["N_t"]])
            state0 = self.model.initial_state(
                variables.get("P_total", torch.tensor(1e-6)), params
            )

            # Compute derivative
            dstate = self.model.forward(t, state, params)
            updated["M_t"] = variables["M_t"] + dstate[0] * 0.1  # Small step
            updated["N_t"] = variables["N_t"] + dstate[1] * 0.1
            updated["m_t"] = variables.get("P_total", torch.tensor(1e-6)) - updated["M_t"]

        # Observation with noise
        if "Y_obs" in variables and "M_t" in updated:
            noise = self.noise_distributions["Y_obs"].sample()
            updated["Y_obs"] = updated["M_t"] + noise * 0.05  # 5% noise

        return updated

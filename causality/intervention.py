"""
Intervention representations for causal reasoning.
"""

import torch
from typing import Dict, Optional, Set
from PINNs.causality.structural_model import AggregationSCM


class Intervention:
    """Base class for causal interventions."""

    def __init__(self, target_variable: str, description: str = ""):
        self.target_variable = target_variable
        self.description = description

    def apply(self, scm: AggregationSCM, 
              current_values: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Apply intervention to variable values."""
        raise NotImplementedError

    def is_valid(self, scm: AggregationSCM) -> bool:
        return scm.is_valid_intervention(self.target_variable)


class DoIntervention(Intervention):
    """
    do(X = x) intervention: sets a variable to a specific value,
    breaking incoming causal edges (Pearl's do-calculus).
    """

    def __init__(self, target_variable: str, value: torch.Tensor,
                 description: str = ""):
        super().__init__(target_variable, description)
        self.value = value

    def apply(self, scm: AggregationSCM,
              current_values: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Set variable to intervention value, removing parent influence."""
        modified = current_values.copy()
        modified[self.target_variable] = self.value
        return modified

    def __repr__(self):
        return f"do({self.target_variable} = {self.value.item():.4e})"


class ParametricIntervention(Intervention):
    """
    Intervention on a model parameter (e.g., changing k_e by 10x).
    Represents experimental manipulations like temperature changes
    that affect rate constants.
    """

    def __init__(self, param_name: str, 
                 operation: str = "multiply",
                 factor: float = 1.0,
                 absolute_value: Optional[float] = None,
                 description: str = ""):
        super().__init__(param_name, description)
        self.operation = operation
        self.factor = factor
        self.absolute_value = absolute_value

    def apply(self, scm: AggregationSCM,
              current_values: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        modified = current_values.copy()

        if self.absolute_value is not None:
            modified[self.target_variable] = torch.tensor(self.absolute_value)
        else:
            current = current_values.get(self.target_variable, torch.tensor(1.0))
            if self.operation == "multiply":
                modified[self.target_variable] = current * self.factor
            elif self.operation == "add":
                modified[self.target_variable] = current + self.factor
            elif self.operation == "log_shift":
                modified[self.target_variable] = current * torch.exp(torch.tensor(self.factor))

        return modified

    def __repr__(self):
        if self.absolute_value is not None:
            return f"do({self.target_variable} = {self.absolute_value:.4e})"
        return f"do({self.target_variable} {self.operation} {self.factor:.2f})"


class MechanismIntervention(Intervention):
    """
    Intervention that activates or deactivates a mechanism.
    e.g., "inhibit secondary nucleation" → set mechanism_secondary_nucleation = 0
    """

    def __init__(self, mechanism_name: str, activate: bool = True,
                 description: str = ""):
        super().__init__(f"mechanism_{mechanism_name}", description)
        self.mechanism_name = mechanism_name
        self.activate = activate

    def apply(self, scm: AggregationSCM,
              current_values: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        modified = current_values.copy()
        modified[self.target_variable] = torch.tensor(1.0 if self.activate else 0.0)
        return modified

    def __repr__(self):
        action = "activate" if self.activate else "inhibit"
        return f"{action}({self.mechanism_name})"

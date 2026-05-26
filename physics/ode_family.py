"""
Base class for amyloid aggregation ODE families.
"""

import torch
from typing import Dict, List, Optional
from PINNs.core.base import ODEFamily
from PINNs.core.types import ParameterBounds


class AggregationODEFamily(ODEFamily):
    """
    Base class for amyloid aggregation kinetic models.

    State vector convention:
        state[0] = M(t)  : total fibril mass concentration
        state[1] = N(t)  : total fibril number concentration
        (optional) state[2] = additional species

    The free monomer concentration is m(t) = P_total - M(t).
    """

    def __init__(self, name: str, state_dim: int,
                 parameter_bounds: Dict[str, ParameterBounds]):
        super().__init__(name, state_dim, parameter_bounds)

    def initial_state(self, total_protein: float,
                      params: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Initial state: no fibrils at t=0.
        state = [M=0, N=0, ...]
        """
        state = torch.zeros(self.state_dim)
        # Store total protein for monomer computation
        self._total_protein = total_protein
        return state

    def free_monomer(self, state: torch.Tensor) -> torch.Tensor:
        """Compute free monomer concentration m(t) = P_total - M(t)."""
        if hasattr(self, '_total_protein'):
            return torch.clamp(self._total_protein - state[0], min=0.0)
        return torch.clamp(state[0], min=0.0)  # Fallback

    def observable_mass(self, state: torch.Tensor) -> torch.Tensor:
        """Extract the observable fibril mass from state vector."""
        return state[0]


class NucleationElongationModel(AggregationODEFamily):
    """
    Generic nucleation-elongation model with configurable mechanism classes.

    dM/dt = k_e * m(t) * N(t)        [elongation]
    dN/dt = k_n * m(t)^n_c           [primary nucleation]
            + k_2 * M(t) * m(t)^n_2  [secondary nucleation, optional]
    """

    def __init__(self, name: str, include_secondary: bool = True):
        bounds = {
            "k_e": ParameterBounds("k_e", 1e-6, 1e4, prior_mean=1e2, physical_unit="M⁻¹s⁻¹"),
            "k_n": ParameterBounds("k_n", 1e-12, 1e-2, prior_mean=1e-6, physical_unit="M^(1-n_c)s⁻¹"),
            "n_c": ParameterBounds("n_c", 1.0, 6.0, prior_mean=2.0, physical_unit="dimensionless"),
        }

        state_dim = 2
        self.include_secondary = include_secondary

        if include_secondary:
            bounds["k_2"] = ParameterBounds("k_2", 1e-12, 1e-2, prior_mean=1e-6, physical_unit="M^(-n_2)s⁻¹")
            bounds["n_2"] = ParameterBounds("n_2", 0.0, 3.0, prior_mean=1.0, physical_unit="dimensionless")

        super().__init__(name, state_dim, bounds)

    def forward(self, t: torch.Tensor, state: torch.Tensor,
                params: Dict[str, torch.Tensor]) -> torch.Tensor:
        m = self.free_monomer(state)
        M = state[0]
        N = state[1]

        # Elongation: adds mass to existing fibrils
        dM = params["k_e"] * m * N

        # Primary nucleation: creates new fibrils from monomers
        dN_primary = params["k_n"] * torch.pow(m, params["n_c"])

        dN = dN_primary

        # Secondary nucleation: creates new fibrils from existing fibril surface
        if self.include_secondary:
            dN_secondary = params["k_2"] * M * torch.pow(m, params["n_2"])
            dN = dN + dN_secondary

        return torch.stack([dM, dN])

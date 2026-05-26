"""
Knowles-Meisl-Terziév (KMT) model for amyloid fibril aggregation.

The classic KMT model describes amyloid aggregation through primary
nucleation, elongation, and secondary nucleation processes.

Reference:
    Knowles, T. P. J., et al. (2009). "An analytical solution to the 
    kinetics of breakable filament assembly." Science, 326(5959), 1533-1537.

    Meisl, G., et al. (2016). "Molecular mechanisms of protein aggregation 
    from global fitting of kinetic models." Nature Protocols, 11(2), 252-272.
"""

import torch
from typing import Dict, Protocol
from PINNs.physics.ode_family import AggregationODEFamily
from PINNs.core.types import ParameterBounds


class KnowlesMeislModel(AggregationODEFamily):
    """
    Standard Knowles-Meisl model with primary nucleation, elongation,
    and optional secondary nucleation.

    State: [M(t), N(t)]
    - M(t): total fibril mass
    - N(t): total fibril number

    Parameters:
    - k_e: elongation rate constant
    - k_n: primary nucleation rate constant  
    - n_c: critical nucleus size (primary)
    - k_2: secondary nucleation rate constant (optional)
    - n_2: secondary nucleus size (optional)
    """

    def __init__(self, include_secondary: bool = True):
        name = "KnowlesMeisl" + ("_secondary" if include_secondary else "_primary_only")
        bounds = {
            "k_e": ParameterBounds("k_e", 1e-6, 1e6, prior_mean=1e3, physical_unit="M⁻¹s⁻¹"),
            "k_n": ParameterBounds("k_n", 1e-15, 1e-3, prior_mean=1e-8, physical_unit="M^(1-n_c)s⁻¹"),
            "n_c": ParameterBounds("n_c", 1.0, 6.0, prior_mean=2.0, physical_unit="dimensionless"),
        }

        state_dim = 2
        self.include_secondary = include_secondary

        if include_secondary:
            bounds["k_2"] = ParameterBounds("k_2", 1e-15, 1e-3, prior_mean=1e-8, physical_unit="M^(-n_2)s⁻¹")
            bounds["n_2"] = ParameterBounds("n_2", 0.0, 3.0, prior_mean=1.0, physical_unit="dimensionless")

        super().__init__(name, state_dim, bounds)

    def forward(self, t: torch.Tensor, state: torch.Tensor,
                params: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Compute time derivatives for the KMT model.

        Args:
            t: time (scalar, unused but required for ODE solver interface)
            state: [M, N] - current fibril mass and number
            params: dictionary of parameter tensors

        Returns:
            [dM/dt, dN/dt]
        """
        m = self.free_monomer(state)  # free monomer
        M = state[0]                  # fibril mass
        N = state[1]                  # fibril number

        # Elongation: mass increases proportionally to free monomer and fibril number
        dM_dt = params["k_e"] * m * N

        # Primary nucleation: new fibrils form from monomers
        dN_primary = params["k_n"] * torch.pow(m, params["n_c"])

        dN_dt = dN_primary

        # Secondary nucleation: new fibrils form on surface of existing fibrils
        if self.include_secondary:
            dN_secondary = params["k_2"] * M * torch.pow(m, params["n_2"])
            dN_dt = dN_dt + dN_secondary

        return torch.stack([dM_dt, dN_dt])

    def get_characteristic_time(self, params: Dict[str, torch.Tensor],
                                total_protein: float) -> torch.Tensor:
        """
        Compute characteristic aggregation time scale.
        Useful for experimental design and nondimensionalization.

        τ ≈ (k_n * k_e^(n_c-1) * P_total^(n_c+1))^(-1/(n_c+1))
        """
        k_n = params["k_n"]
        k_e = params["k_e"]
        n_c = params["n_c"]
        P0 = total_protein

        tau = torch.pow(k_n * torch.pow(k_e, n_c - 1) * torch.pow(P0, n_c + 1), 
                       -1.0 / (n_c + 1))
        return tau

    def get_lag_time_approximation(self, params: Dict[str, torch.Tensor],
                                   total_protein: float) -> torch.Tensor:
        """
        Approximate lag time before significant aggregation.
        Based on linear stability analysis of the KMT equations.
        """
        tau = self.get_characteristic_time(params, total_protein)
        # Lag time is roughly 2-3 characteristic times
        return 2.5 * tau

"""
Extended Knowles-Meisl variants incorporating additional biophysical mechanisms.

These models extend the classic KMT framework to include:
- Fragmentation (breakage of existing fibrils)
- Saturated elongation (monomer depletion or surface saturation)
- Surface-catalyzed nucleation
- Multi-phase aggregation
"""

import torch
from typing import Dict
from PINNs.physics.ode_family import AggregationODEFamily
from PINNs.core.types import ParameterBounds


class ExtendedKMModel(AggregationODEFamily):
    """
    Extended Knowles-Meisl model with fragmentation and saturation.

    Additional mechanisms:
    - Fragmentation: existing fibrils break, increasing number
    - Saturated elongation: elongation rate decreases at high mass

    State: [M(t), N(t)]
    """

    def __init__(self, include_fragmentation: bool = True,
                 include_saturation: bool = False):
        name = "ExtendedKM"
        if include_fragmentation:
            name += "_frag"
        if include_saturation:
            name += "_sat"

        bounds = {
            "k_e": ParameterBounds("k_e", 1e-6, 1e6, prior_mean=1e3, physical_unit="M⁻¹s⁻¹"),
            "k_n": ParameterBounds("k_n", 1e-15, 1e-3, prior_mean=1e-8, physical_unit="M^(1-n_c)s⁻¹"),
            "n_c": ParameterBounds("n_c", 1.0, 6.0, prior_mean=2.0, physical_unit="dimensionless"),
            "k_2": ParameterBounds("k_2", 1e-15, 1e-3, prior_mean=1e-8, physical_unit="M^(-n_2)s⁻¹"),
            "n_2": ParameterBounds("n_2", 0.0, 3.0, prior_mean=1.0, physical_unit="dimensionless"),
        }

        self.include_fragmentation = include_fragmentation
        self.include_saturation = include_saturation

        if include_fragmentation:
            bounds["k_f"] = ParameterBounds("k_f", 1e-10, 1e-2, prior_mean=1e-5, physical_unit="s⁻¹")

        if include_saturation:
            bounds["K_sat"] = ParameterBounds("K_sat", 1e-6, 1e2, prior_mean=1e-2, physical_unit="M")
            bounds["n_sat"] = ParameterBounds("n_sat", 0.5, 4.0, prior_mean=1.0, physical_unit="dimensionless")

        super().__init__(name, 2, bounds)

    def forward(self, t: torch.Tensor, state: torch.Tensor,
                params: Dict[str, torch.Tensor]) -> torch.Tensor:
        m = self.free_monomer(state)
        M = state[0]
        N = state[1]

        # Base elongation
        elongation = params["k_e"] * m * N

        # Saturated elongation: Langmuir-like saturation
        if self.include_saturation:
            saturation_factor = 1.0 / (1.0 + torch.pow(M / params["K_sat"], params["n_sat"]))
            elongation = elongation * saturation_factor

        dM_dt = elongation

        # Nucleation processes
        dN_primary = params["k_n"] * torch.pow(m, params["n_c"])
        dN_secondary = params["k_2"] * M * torch.pow(m, params["n_2"])
        dN_dt = dN_primary + dN_secondary

        # Fragmentation: increases number, redistributes mass
        if self.include_fragmentation:
            dN_frag = params["k_f"] * N  # fibrils break, number increases
            dN_dt = dN_dt + dN_frag
            # Fragmentation does not change total mass (conserved)

        return torch.stack([dM_dt, dN_dt])


class SurfaceCatalyzedModel(AggregationODEFamily):
    """
    Model with explicit surface-catalyzed secondary nucleation.

    Secondary nucleation rate depends on fibril surface area,
    approximated as proportional to N^(2/3) for spherical/rod-like fibrils.
    """

    def __init__(self):
        bounds = {
            "k_e": ParameterBounds("k_e", 1e-6, 1e6, prior_mean=1e3, physical_unit="M⁻¹s⁻¹"),
            "k_n": ParameterBounds("k_n", 1e-15, 1e-3, prior_mean=1e-8, physical_unit="M^(1-n_c)s⁻¹"),
            "n_c": ParameterBounds("n_c", 1.0, 6.0, prior_mean=2.0, physical_unit="dimensionless"),
            "k_surf": ParameterBounds("k_surf", 1e-15, 1e-3, prior_mean=1e-8, physical_unit="M^(-n_surf)s⁻¹"),
            "n_surf": ParameterBounds("n_surf", 0.0, 3.0, prior_mean=1.0, physical_unit="dimensionless"),
            "surface_exponent": ParameterBounds("surface_exponent", 0.3, 1.0, prior_mean=0.67, physical_unit="dimensionless"),
        }
        super().__init__("SurfaceCatalyzed", 2, bounds)

    def forward(self, t: torch.Tensor, state: torch.Tensor,
                params: Dict[str, torch.Tensor]) -> torch.Tensor:
        m = self.free_monomer(state)
        M = state[0]
        N = state[1]

        dM_dt = params["k_e"] * m * N

        dN_primary = params["k_n"] * torch.pow(m, params["n_c"])

        # Surface-catalyzed: rate depends on N^surface_exponent (surface area proxy)
        surface_area_proxy = torch.pow(N, params["surface_exponent"])
        dN_surface = params["k_surf"] * surface_area_proxy * torch.pow(m, params["n_surf"])

        dN_dt = dN_primary + dN_surface

        return torch.stack([dM_dt, dN_dt])

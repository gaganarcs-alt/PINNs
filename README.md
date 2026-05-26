# PINNs: Mechanistic Scientific Inference Framework

A publication-grade mechanistic scientific reasoning framework for amyloid aggregation kinetics and biomarker inference.

> **This is NOT a standard PINN project.** The framework functions as:
> - A mechanistic scientific inference engine
> - A falsifiable hypothesis reasoning system  
> - An uncertainty-aware computational epistemology framework

## Core Philosophy

1. **Physics models are hypotheses, not ground truth.**
2. **Scientific reasoning requires propositions and evidence.**
3. **Residuals are symptoms, not direct biological explanations.**
4. **Uncertainty must be foundational, not modular.**
5. **Identifiability and falsifiability are central design constraints.**
6. **Experimental design and scientific discovery are closed-loop processes.**

## Architecture

```
PINNs/
├── core/              # Base classes, types, protocols
│   ├── types.py       # Scientific reasoning enums, data structures
│   └── base.py        # Abstract base classes (Proposition, ODEFamily, etc.)
│
├── epistemology/      # Belief states, evidence, falsification, revision
│   ├── proposition.py       # Mechanistic and parameter propositions
│   ├── belief_state.py      # Structured belief state management
│   ├── evidence.py          # Evidence types and likelihoods
│   ├── falsification.py     # Falsification engine
│   └── revision.py          # Bayesian belief revision policies
│
├── physics/           # Competing mechanistic ODE hypotheses
│   ├── ode_family.py        # Base aggregation ODE family
│   ├── knowles_meisl.py     # Knowles-Meisl-Terziév model
│   ├── extended_km.py       # Extended KM with fragmentation/saturation
│   └── criticism.py         # Model criticism and diagnostics
│
├── probability/       # Probabilistic states, trajectories, uncertainty
│   ├── state.py             # Probabilistic state representations
│   ├── trajectory.py        # Probabilistic trajectories
│   ├── mechanism.py         # Uncertainty over competing mechanisms
│   └── propagation.py       # Uncertainty propagation (MC, unscented)
│
├── inference/         # Bayesian estimation, encoders, identifiability
│   ├── encoder.py           # Biomarker and residual encoders
│   ├── bayesian.py          # Hierarchical Bayesian inference
│   └── identifiability.py   # Profile likelihood and sensitivity analysis
│
├── causality/         # Structural causal models, interventions, counterfactuals
│   ├── structural_model.py  # Aggregation SCM
│   ├── intervention.py      # Intervention types
│   ├── validation.py      # Causal validation engine
│   └── counterfactual.py  # Counterfactual reasoning engine
│
├── experiment/        # Active experiment design and analysis
│   ├── design.py            # Information gain experiment designer
│   ├── execution.py         # Simulated experiment executor
│   └── analysis.py          # Hierarchical experiment analysis
│
└── run_scientific_discovery.py  # Master discovery pipeline
```

## Installation

```bash
pip install torch numpy
```

## Quick Start

```python
from PINNs.run_scientific_discovery import run_scientific_discovery

results = run_scientific_discovery()
```

This executes the full 10-phase discovery pipeline:
1. Initialize belief state with competing hypotheses
2. Instantiate mechanistic models (KMT, Extended KM, Surface-catalyzed)
3. Design initial experiment (maximize expected information gain)
4. Execute simulated experiment with realistic noise
5. Infer parameters via MAP + Bayesian posterior
6. Criticize models and detect falsification events
7. Compare mechanisms and update beliefs
8. Validate causal claims through intervention analysis
9. Generate counterfactual predictions
10. Recommend next experiment

## Key Capabilities

| Capability | Module | Description |
|------------|--------|-------------|
| Bayesian mechanistic inference | `inference.bayesian` | Hierarchical Bayes with heteroscedastic noise, censored data |
| Probabilistic ODE systems | `probability` | Monte Carlo and unscented uncertainty propagation |
| Structural uncertainty | `probability.mechanism` | Model comparison via Bayes factors |
| Hypothesis tracking | `epistemology` | Propositions with belief states and revision |
| Falsification logic | `epistemology.falsification` | Residual diagnostics trigger falsification |
| Counterfactual reasoning | `causality.counterfactual` | Pearl-style abduction-action-prediction |
| Intervention validation | `causality.validation` | Causal claims tested against predictions |
| Active experiment design | `experiment.design` | Maximize expected information gain |
| Identifiability analysis | `inference.identifiability` | Structural and practical identifiability |
| Residual diagnostics | `physics.criticism` | Mechanistic suggestions from residual structure |

## Design Principles

- **No infrastructure bloat** — every module improves falsifiability, identifiability, mechanistic insight, or scientific reasoning
- **Neural networks are likelihood tools** — not the source of scientific reasoning
- **Residuals generate candidate hypotheses** — they do not directly conclude biology
- **Scientific reasoning remains mechanistically grounded** — all claims trace to physical parameters

## Citation

If you use this framework in your research, please cite the underlying mechanistic modeling literature:

- Knowles, T. P. J., et al. (2009). "An analytical solution to the kinetics of breakable filament assembly." *Science*, 326(5959), 1533-1537.
- Meisl, G., et al. (2016). "Molecular mechanisms of protein aggregation from global fitting of kinetic models." *Nature Protocols*, 11(2), 252-272.

## License

MIT License — open for scientific research and collaboration.

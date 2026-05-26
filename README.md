# PINNs — Amyloid-β Aggregation Kinetics

**Physics-Informed Neural Networks for Alzheimer's Disease Biomarker Discovery**

A three-script pipeline that downloads, filters, and preprocesses Aβ40/42 kinetic
curves from CPAD 2.0, then feeds them to a PINN that extracts mechanistic rate
constants (k_n, k_+, k_2) as potential early diagnostic biomarkers.

---

## The Three-Step Workflow

```
CPAD 2.0 database
      │
      ▼  Step 1: Downloader.py
      │  Scrapes Aβ40 + Aβ42 ThT fluorescence kinetics
      │  331 raw CSV files  →  CSV Data Files/
      │
      ▼  Step 2: Sigmoid_Detector.py
      │  ML ensemble (XGBoost + RF + LR) classifies sigmoidal vs non-sigmoidal
      │  81 clean sigmoid curves  →  Sigmoid/{Protein}/{Class}/
      │
      ▼  Step 3: Pipeline.py
         Preprocess, augment, and format for PINN training
         481 curves (augmented)  →  Processed_Data/{Protein}/{Class}/PhysicsReady/
```

---

## Quick Start

```bash
pip install -r requirements.txt

# 1. Download kinetics data from CPAD 2.0
python Downloader.py
# → Prompts for dataset / protein / mutation / method filter

# 2. Classify sigmoid curves
python Sigmoid_Detector.py CSV\ Data\ Files/ . --labels ground_truth.txt
# → Creates Sigmoid/ with ABeta40/ and ABeta42/ subfolders

# 3. Preprocess for PINN training
python Pipeline.py
# → Creates Processed_Data/ with PhysicsReady CSVs and metadata.csv
```

---

## Scripts

### `Downloader.py`
Interactive scraper for the [CPAD 2.0](https://web.iitm.ac.in/bioinfo2/cpad2) database.
- Headless Chrome via Selenium
- Handles CSRF, pagination, lazy rendering
- Downloads CSVs for all selected entry IDs (T-XXXX format)
- **Tested and working** — retrieves 331 Aβ entries

### `Sigmoid_Detector.py`
ML ensemble classifier to filter valid sigmoidal curves.
- Feature extraction: Boltzmann fit R², Hill R², three-phase score, monotonicity, derivative peakedness, lag fraction (17 features total)
- Ensemble: Logistic Regression + Random Forest + XGBoost (soft-voting)
- Threshold tuned by 5-fold CV F1 maximisation
- Routes positives into `Sigmoid/ABeta40/Wild_type/`, `.../Single_Mutation/` etc.
- **Tested and working** — >90% precision/recall on validation set

### `Pipeline.py`  *(v19-clean)*
Preprocessing pipeline — does exactly what's needed, nothing more.

| Stage | What it does | Why it matters |
|-------|-------------|----------------|
| **Parse** | Reads CPAD comma-separated arrays, converts units → minutes | CPAD stores time/y as strings; units vary (h, min, s) |
| **Interpolate** | PCHIP to uniform 120-point grid | PINN needs fixed-length input; PCHIP preserves sigmoid monotonicity |
| **Normalize** | 2nd–98th percentile robust scaling → [0, 1] | Avoids single-point outlier dominance (ThT spikes) |
| **Phase detect** | Ruptures PELT changepoint → lag/growth/plateau labels | Kinetic phases have different physics; phase-specific weighting improves PINN |
| **Derivatives** | Phase-aware local polynomial regression (dm/dt, d²m/dt²) | Needed for ODE residual loss; tighter window in growth preserves inflection |
| **SNR / quality** | Baseline MAD signal-to-noise ratio | Flags flat/noisy curves; adjusts training weights |
| **Mass conservation** | agg_estimate = m0 − m(t) | PINN physics loss requires explicit aggregate variable |
| **ODE hints** | Fit Knowles-Meisl ODE → initial k_n, k_+, k_2 | Warm-starts PINN encoder; prevents NaN from poor initialization |
| **Weights** | Phase-prior × quality × augmentation discount | PINN loss weighted by information content per time point |
| **Augmentation** | AR noise + amplitude scale + time warp, shape-validated | Balances WT vs mutant classes; improves PINN generalization |
| **Global norm** | Median/IQR z-score across all curves | Stable multi-protein training |
| **Splits** | Condition-stratified train/val/test | Prevents data leakage (same condition never in both train and test) |

---

## PhysicsReady Output Format

Each `Processed_Data/{Protein}/{Class}/PhysicsReady/{stem}.csv` contains:

| Column | Description |
|--------|-------------|
| `t_norm` | Normalized time [0, 1] |
| `t_real` | Real time (minutes) |
| `m_real` | Local-normalized monomer signal [0, 1] |
| `agg_estimate` | Estimated aggregated fraction (m0 − m) |
| `dm_dt` | First derivative dM/dt |
| `d2m_dt2` | Second derivative d²M/dt² |
| `phase` | lag / growth / plateau |
| `p_lag`, `p_growth`, `p_plateau` | Soft phase probabilities |
| `weight` | Per-point PINN training weight |
| `ode_residual` | Normalized ODE residual (debugging / warm-start) |
| `m0_uM` | Initial monomer concentration (µM) |
| `temperature_C` | Temperature (°C) |
| `ph` | pH |
| `m_global` | Globally normalized signal |
| `is_augmented` | 0 = original, 1 = synthetic |
| `init_kn`, `init_kp`, `init_k2` | ODE warm-start rate constants |
| `ode_fit_mse` | ODE fit quality (lower = better initialization) |

---

## Dataset Summary

| Protein | Wild-type | Mutants | Known mutations |
|---------|-----------|---------|----------------|
| Aβ40 | 14 | 13 | Arctic (E22G), Iowa (D23N), Italian (E22K), Flemish (A21G), A2V, A2T |
| Aβ42 | 48 | 6 | Familial AD mutations |

**Known limitation:** Aβ42 has a concentration confound — WT measured at 5–20 µM, mutants at 2–6 µM with zero overlap. The PINN mitigates this via:
1. m0_uM conditioning (5-variable z-score conditioning)
2. Reference concentration rescaling using Knowles-Meisl scaling law
3. Separate per-protein analysis

---

## What Else Matters Beyond Pipeline (for PINN Training)

Beyond the four core steps (interpolation, normalization, augmentation, weighting), these are **genuinely important**:

1. **ODE residual hints** *(already in pipeline)* — initializes PINN rate constants to physically plausible values. Without this, k_n and k_2 span 10 orders of magnitude and the PINN frequently diverges or converges to the wrong local minimum.

2. **Mass conservation** *(already in pipeline)* — `agg_estimate` gives the PINN an explicit aggregate target so the physics loss can enforce dM/dt = f(M, agg, θ) directly.

3. **Condition-stratified splits** *(already in pipeline)* — the most common form of data leakage in small kinetics datasets is same-condition curves in both train and test (different replicates of the same experiment look nearly identical).

4. **Reference concentration rescaling** *(in PINN code, not pipeline)* — before computing biomarker differences between WT and mutant, rescale all inferred k_n and k_2 to a common reference m0 using the Knowles-Meisl scaling law: k_n(ref) = k_n × (m0_ref/m0)^n_c. Without this, concentration differences dominate.

5. **Curriculum learning** *(in PINN code)* — ramp physics weight w_phys from 0.001 → 0.005 over 150 epochs. Starting with full physics weight causes the network to get stuck in physically-feasible but data-mismatched solutions early in training.

6. **Collocation points** *(optional, in PINN code)* — sample additional (t, m) pairs from the ODE domain (not just where data exists) to enforce the physics loss across the full time range, not just at measurement times.

---

## Data Source

- **CPAD 2.0** — Curated Protein Aggregation Database: https://web.iitm.ac.in/bioinfo2/cpad2
- **Knowles-Meisl-Terziév model:** Knowles et al. (2009), *Science* 326:1533; Meisl et al. (2016), *Nature Protocols* 11:252

## Installation

```bash
pip install torch numpy scipy pandas ruptures scikit-learn xgboost selenium webdriver-manager beautifulsoup4 lxml requests joblib
```

## License

MIT License — open for scientific research and collaboration.

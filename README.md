# CPAD 2.0 → PINN: Amyloid Aggregation Kinetics Pipeline

A three-step workflow that downloads, classifies, and preprocesses Aβ40/42 ThT fluorescence kinetic curves from the **CPAD 2.0** database into physics-ready training data for Physics-Informed Neural Networks (PINNs).

---

## Workflow Overview

```
Step 1: Downloader.py        →  CSV Data Files/   (331 raw CPAD curves)
Step 2: Sigmoid_Detector.py  →  Sigmoid/           (82 sigmoidal curves)
Step 3: Pipeline.py          →  Processed_Data/    (816 PhysicsReady CSVs)
```

---

## Step 1 — Downloader.py

**Downloads** all Aβ40 and Aβ42 ThT fluorescence kinetic curves from the [CPAD 2.0 database](http://cpad.nitrkl.ac.in/).

- Uses Selenium to navigate CPAD's paginated, lazy-rendered UI
- Handles R-, T-, O- entry ID prefixes and CSRF tokens
- Saves each curve as `CSV Data Files/T-XXXX.csv`

**Result:** `CSV Data Files/` — 331 CSV files (138 Aβ40, 193 Aβ42)

**Usage:**
```bash
python Downloader.py
```

---

## Step 2 — Sigmoid_Detector.py

**Classifies** which raw curves exhibit sigmoidal (nucleation-dependent) aggregation kinetics using a machine-learning ensemble.

Features extracted per curve (17 total):
- Boltzmann and Hill sigmoid fits (R²)
- Three-phase score (lag → growth → plateau)
- Monotonicity, derivative peakedness, lag fraction, SNR, etc.

Classifier: soft-voting ensemble of Logistic Regression + Random Forest + XGBoost
- 5-fold CV F1 = 0.9576, Precision = 0.9405, Recall = 0.9753

Routes sigmoid positives to `Sigmoid/{Protein}/{Class}/` layout.

**Result:** `Sigmoid/` — 82 sigmoidal curves across:
- `ABeta40/Wild_type/` (17), `ABeta40/Single_Mutation/` (6), `ABeta40/Double_Mutation/` (1)
- `ABeta42/Wild_type/` (51), `ABeta42/Single_Mutation/` (5), `ABeta42/Double_Mutation/` (2)

**Usage:**
```bash
python Sigmoid_Detector.py
```

---

## Step 3 — Pipeline.py

**Preprocesses** sigmoid curves into 21-column PhysicsReady DataFrames for PINN training.

What it does:
1. **Parse** raw CPAD comma-separated arrays, convert time units to minutes
2. **Interpolate** to a uniform 120-point grid (PCHIP — preserves sigmoid monotonicity)
3. **Normalize** locally (robust 2nd–98th percentile → [0, 1])
4. **Detect phases** (lag / growth / plateau) via ruptures PELT changepoint detection
5. **Compute weights** using Knowles-Meisl kinetic phase priors (lag=0.35, growth=0.50, plateau=0.15)
6. **Augment** with physically-realistic synthetic variants (AR(1) noise, amplitude ±7%, time warp ±4%)
7. **Mass conservation**: `agg_estimate = m0 − m(t)` gives explicit aggregate target
8. **ODE residual hints**: fits Knowles-Meisl ODEs (differential evolution + Nelder-Mead) for PINN warm-start
9. **Global normalization** (median/IQR z-score) across all curves of each protein
10. **Condition-stratified splits** (train 70% / val 15% / test 15%)

**PhysicsReady columns (21):**
```
t_norm, t_real, m_real, agg_estimate, dm_dt, d2m_dt2,
phase, p_lag, p_growth, p_plateau, weight, ode_residual,
m0_uM, temperature_C, ph, m_global, is_augmented,
init_kn, init_kp, init_k2, ode_fit_mse
```

**Result:** `Processed_Data/` — 816 PhysicsReady CSVs (82 base + augmented; train=440 / val=86 / test=86 unique curves)

**Usage:**
```bash
python Pipeline.py
```

---

## Installation

```bash
pip install -r requirements.txt
```

> **Note:** Downloader.py requires a Chrome/Chromium browser and matching ChromeDriver in PATH.

---

## Physics Background

The Knowles-Meisl model describes amyloid aggregation as competing nucleation pathways:

- **Primary nucleation** (k_n): monomers → nucleus (rate ∝ m^n_c)
- **Elongation** (k_+): monomer addition to fibril ends (rate ∝ m × P)
- **Secondary nucleation** (k_2): fibril surface catalyzes new nuclei (rate ∝ m^n_2 × M)

ODE residual hints pre-fit these rate constants to warm-start the PINN encoder, dramatically reducing training time for multi-condition generalisation.

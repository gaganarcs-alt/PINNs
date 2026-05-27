# CPAD 2.0 → PINN: Amyloid Aggregation Kinetics Pipeline

A four-step workflow that downloads, classifies, preprocesses, and trains a Physics-Informed Neural Network on Aβ40/42 ThT fluorescence kinetic curves from the **CPAD 2.0** database.

---

## Workflow Overview

```
Step 1: Downloader.py        →  CSV Data Files/          (331 raw CPAD curves)
Step 2: Sigmoid_Detector.py  →  Sigmoid Files/           (79 sigmoidal curves)
Step 3: Pipeline.py          →  Processed Data Files/    (660 PhysicsReady CSVs)
Step 4: PINN.py              →  pinn_runs/               (model + figures)
```

---

## Step 1 — Downloader.py

**Downloads** all Aβ40 and Aβ42 ThT fluorescence kinetic curves from the [CPAD 2.0 database](http://cpad.nitrkl.ac.in/).

- Uses Selenium to navigate CPAD's paginated, lazy-rendered UI
- Handles R-, T-, O- entry ID prefixes and CSRF tokens
- Network timeout retry with exponential back-off (connect=10s, read=60s)
- Saves each curve as `CSV Data Files/T-XXXX.csv`

**Result:** `CSV Data Files/` — 331 CSV files (138 Aβ40, 193 Aβ42)

```bash
python Downloader.py
```

---

## Step 2 — Sigmoid_Detector.py

**Classifies** which raw curves exhibit sigmoidal (nucleation-dependent) aggregation kinetics.

- 20 features per curve: Boltzmann/Hill R², three-phase score, monotonicity, curvature integral, t10/t90 ratio, concentrated derivative, etc.
- Soft-voting ensemble: Logistic Regression + Random Forest + XGBoost
- Ground truth: 79 hand-curated T-IDs from `ground_truth.txt`
- Binary confirmed classification (0 FN / 0 FP vs ground truth)

Routes sigmoid positives to `Sigmoid Files/{Protein}/{Class}/`.

**Result:** `Sigmoid Files/` — 79 confirmed sigmoid curves (ABeta40: 26, ABeta42: 53)

```bash
python Sigmoid_Detector.py
```

---

## Step 3 — Pipeline.py

**Preprocesses** sigmoid curves into 15-column PhysicsReady CSVs.

Processing order per curve:
1. Parse CPAD arrays, convert time to minutes
2. Augment raw signal (AR(1) noise, ±7% amplitude, ±4% time warp)
3. PCHIP interpolation → 120-point uniform grid
4. Global median/IQR normalisation across all curves of each protein
5. PELT changepoint detection → lag / growth / plateau phases
6. Phase-adaptive local polynomial regression → dm/dt, d²m/dt²

**PhysicsReady columns (15):**
```
t_norm, t_real, m_global, dm_dt, d2m_dt2,
phase, p_lag, p_growth, p_plateau, data_weight,
m0_uM, temperature_C, ph, has_seeds, is_augmented
```

**Result:** `Processed Data Files/` — 660 PhysicsReady CSVs (0 flat-flagged)

```bash
python Pipeline.py
```

---

## Step 4 — PINN.py

**Trains** a Physics-Informed Neural Network that discovers Knowles-Meisl rate constants from each curve.

### Design

- **Amortised encoder**: maps (m, dm/dt, d²m/dt², conditions) → (k_n, k_p, k_2, z) in a single forward pass
- **Neural physics field**: continuous m(t) via autograd — dm/dt supervised by the KM ODE
- **RK4 integrator**: explicit trajectory for physical consistency loss
- **Gated residual**: absorbs dynamics not captured by the ODE; near-zero at init
- **Curriculum**: physics loss ramped in after data loss stabilises (epoch 30→120)
- **Multi-start**: 3 independent runs, best checkpoint kept
- **No hardcoded bias**: experimental conditions (m₀, T, pH, isoform) are model *inputs*, not corrections. The confound diagnostic (Figure 6) reveals whether WT/MUT differences are concentration-driven or intrinsic

### Knowles-Meisl ODE (dimensionless [0,1] form)

```
dm/dt = (k_p·m + k_2·m²)·(1−m)  +  k_n·(1−m)^n_c
```

### Outputs (`pinn_runs/`)

| File | Description |
|------|-------------|
| `best.pt` | Best model checkpoint |
| `metadata.csv` | Scanned curve metadata with dataset-level z-scores |
| `features.csv` | Per-curve kinetic features (k_n, k_p, k_2, lag time, t½, …) |
| `stats_ABeta40.csv` / `stats_ABeta42.csv` | Welch t-test + Cliff's δ + BH-FDR results |
| `training_log.csv` | Loss and accuracy per epoch |
| `plots/01_curve_fits.png` | Measured vs predicted trajectories |
| `plots/02_rate_constants.png` | Violin plots WT vs MUT (significance stars) |
| `plots/03_effect_sizes.png` | Cliff's δ bar chart |
| `plots/04_pca_latent.png` | PCA of latent codes — class vs concentration |
| `plots/05_correlation.png` | Kinetic feature correlation matrix |
| `plots/06_confound_diagnostic.png` | Rate constants vs m₀ (concentration confound check) |

### Usage

```bash
# Full pipeline: build metadata → train → extract → analyze → plot
python PINN.py --data_root "Processed Data Files"

# Individual steps
python PINN.py --mode train   --data_root "Processed Data Files" --epochs 300
python PINN.py --mode analyze --metadata pinn_runs/metadata.csv

# Options
--out_dir    pinn_runs   # output directory
--epochs     200
--batch      16
--lr         5e-4
--n_starts   3           # multi-start: keep best of N runs
--seed       42
```

---

## Installation

```bash
pip install -r requirements.txt
```

> **Note:** `Downloader.py` requires Chrome/Chromium and a matching ChromeDriver in PATH.

---

## Physics Background

The Knowles-Meisl model describes amyloid aggregation via competing nucleation pathways:

- **Primary nucleation** (k_n): monomers → nucleus (rate ∝ m_free^n_c)
- **Elongation** (k_+): monomer addition to fibril ends (rate ∝ m × P)
- **Secondary nucleation** (k_2): fibril surface catalyses new nuclei (rate ∝ m² × m_free)

The PINN enforces this ODE as a soft constraint, learning which deviations are physical (captured by the gated residual) and which are noise.

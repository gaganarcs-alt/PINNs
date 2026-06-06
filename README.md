# Amyloid Aggregation Kinetics — Physics-Informed Neural Network

> Decoding the molecular clock of Alzheimer's: a four-step pipeline that
> downloads ThT fluorescence curves, classifies sigmoidal aggregation
> behaviour, preprocesses them with HMM-guided phase detection, and trains
> a hybrid PINN to extract biophysically meaningful rate constants from
> wild-type and mutant Aβ40/42.

---

## Why This Project Exists

Amyloid protein aggregation — the self-assembly of soluble peptides into
ordered fibrillar plaques — underlies Alzheimer's disease, Parkinson's
disease, type-2 diabetes, and dozens of other conditions. The kinetics of
this process are captured by the **Knowles–Meisl** model, which
distinguishes three competing mechanisms: *primary nucleation* (spontaneous
seed formation), *elongation* (monomer addition to existing fibrils), and
*secondary nucleation* (fibril surfaces catalysing new seeds). The rate
constants k_n, k₊, and k₂ encode these mechanisms and are the closest
thing biology has to a molecular fingerprint of aggregation.

Measuring them directly requires costly, time-consuming experiments.
**This project instead learns them** from publicly available ThT
fluorescence curves using a physics-informed neural network that treats the
Knowles–Meisl ODE as a hard structural constraint on every prediction.

The CPAD 2.0 database holds hundreds of such curves for Aβ40 and Aβ42,
covering wild-type peptides as well as single- and double-point mutations
known to accelerate or delay aggregation. By training on the full dataset
and extracting per-curve rate constants, we can ask: *which mutations
change which rate constant, by how much, and is the effect driven by
intrinsic chemistry or simply by a difference in protein concentration?*

---

## Key Results at a Glance

| Metric | Value |
|---|---|
| Curve-fit R² (overall) | **0.888** |
| Curve-fit RMSE | 0.135 |
| AUC — WT vs Mutant | **0.981** (F1 = 0.990) |
| AUC — Aβ40 vs Aβ42 | **0.994** (F1 = 1.000) |
| AUC — Single vs Double mutation | **1.000** (F1 = 1.000) |
| Mean k_n (primary nucleation) | 0.273 ± s.d. |
| Mean k₊ (elongation) | 11.30 ± s.d. |
| Mean k₂ (secondary nucleation) | 4.36 ± s.d. |
| Training curves (after augmentation) | 200 (79 original + 121 synthetic) |

Aβ42 double mutants show the most dramatic differences from wild-type:
shorter lag phases (*p* < 1 × 10⁻⁹), higher primary nucleation rates
(**k_n** roughly 3× wild-type), and steeper growth — consistent with
clinical evidence that these mutations accelerate disease onset.

<p align="center">
  <img src="PINNs_Output/Figures/Figure01_representative_fits.png" width="700"
       alt="Representative PINN fits to ThT fluorescence curves">
  <br><em>Figure 1 — PINN predictions (lines) overlaid on measured ThT
  fluorescence curves (points) for selected Aβ40 and Aβ42 samples.</em>
</p>

<p align="center">
  <img src="PINNs_Output/Figures/Figure17_summary.png" width="700"
       alt="Summary of kinetic rate constants by group">
  <br><em>Figure 17 — Summary dashboard: rate constants, phase occupancy,
  and classification performance across all biological groups.</em>
</p>

---

## Pipeline Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│  CPAD 2.0 database  (http://cpad.nitrkl.ac.in/)                     │
└───────────────────────────────┬─────────────────────────────────────┘
                                │ Selenium scraper
                                ▼
                     ┌──────────────────────┐
  Step 1             │    Downloader.py     │   331 raw ThT curves
                     └──────────┬───────────┘   CSV Data Files/
                                │ feature extraction + ensemble ML
                                ▼
                     ┌──────────────────────┐
  Step 2             │ Sigmoid_Detector.py  │    79 sigmoidal curves
                     └──────────┬───────────┘   Sigmoid Files/
                                │ HMM phases + PCHIP + augmentation
                                ▼
                     ┌──────────────────────┐
  Step 3             │    Pipeline.py       │   200 PINN-ready CSVs
                     └──────────┬───────────┘   Processed_Data/
                                │ Adam → SSBroyden hybrid PINN
                                ▼
                     ┌──────────────────────┐
  Step 4             │      PINNs.py        │   rate constants + figures
                     └──────────────────────┘   PINNs_Output/
```

---

## Step 1 — `Downloader.py`

Downloads all Aβ40 and Aβ42 ThT fluorescence kinetic curves from the
[CPAD 2.0 database](http://cpad.nitrkl.ac.in/).

**What it does**
- Drives a headless Chrome session via Selenium to navigate CPAD's
  paginated, JavaScript-rendered table UI
- Handles three entry-ID prefixes (T-, R-, O-), CSRF tokens, and lazy
  loading with explicit-wait polling
- Retries failed downloads with exponential back-off (2 s → 4 s → 8 s →
  16 s) up to four times per curve
- Saves each curve as a self-contained CSV with time series, metadata,
  and experimental conditions

**Outputs:** `CSV Data Files/` — 331 CSV files (138 Aβ40, 193 Aβ42)

```bash
python Downloader.py
# interactive: select dataset / protein / mutation / method
# optional flags: --force  re-download existing files
#                 --workers 3  parallel threads (default)
```

> **Requires** Chrome/Chromium and a matching ChromeDriver in PATH (or
> `webdriver-manager` installed, which manages the driver automatically).

---

## Step 2 — `Sigmoid_Detector.py`

Classifies which raw curves show genuine sigmoidal (nucleation-dependent)
aggregation kinetics, filtering out noisy monotone rises, flat lines, and
measurement artefacts.

**Feature engineering — 20 descriptors per curve**

| Feature group | Features |
|---|---|
| Model fits | Boltzmann R², Hill R², linear R², exponential R² |
| Shape | three-phase score, monotonicity, dynamic range |
| Derivative | peakedness, rise symmetry, concentrated derivative |
| Baseline / plateau | mean, flatness, start/end levels |
| Temporal | lag fraction, t₁₀/t₉₀ ratio, AUC balance |
| Curvature | curvature integral, smoothness |
| Size | point count |

**Ensemble classifier**
A soft-voting ensemble of Logistic Regression, Random Forest, and XGBoost
is trained on 79 hand-curated ground-truth sigmoids from `ground_truth.txt`
and scored by 5-fold cross-validation F1. The probability threshold is
tuned on the CV out-of-fold predictions, then the model is re-fit on all
data. A fingerprint-based cache (`.sigmoid_model_cache.joblib`) avoids
retraining when the data has not changed.

The classifier achieves **0 false negatives / 0 false positives** on all
331 curves relative to the hand-curated ground truth.

**Outputs:** `Sigmoid Files/{Protein}/{Wild_type | Single_Mutation | Double_Mutation}/`

```bash
python Sigmoid_Detector.py
# optional: --heldout     20% held-out test metrics
#           --multiseed   mean ± std across 5 seeds
#           --grid-search tune hyperparameters (slow)
#           --shap        SHAP feature attribution (needs shap)
#           --threshold 0.45  override CV-tuned threshold
```

---

## Step 3 — `Pipeline.py`

Transforms the 79 sigmoidal curves into 200 fully preprocessed, phase-
annotated PINN-ready CSVs through eight deterministic stages.

### Stage-by-stage summary

| # | Stage | What happens |
|---|---|---|
| 1 | **Parsing** | Read CPAD arrays; convert time to minutes; validate length, monotonicity, and signal range |
| 2 | **Augmentation** | Generate biologically faithful synthetic replicates via composite AR(1) + Gaussian + heteroscedastic noise; each replicate is accepted only if all six kinetic features (lag, max slope, inflection, t₁₀, t₅₀, t₉₀) stay within tight tolerances (≤ 3–5%) of the original |
| 3 | **Interpolation** | PCHIP (shape-preserving cubic Hermite) resampling onto a uniform 120-point grid |
| 4 | **Normalisation** | Time and signal independently min–max scaled to [0, 1]; SNR estimated from baseline / plateau variance |
| 5 | **Derivatives** | First and second derivatives via a locally-weighted polynomial regression (Savitzky–Golay-like) at each point |
| 6 | **HMM phase detection** | A 3-state left-to-right Gaussian HMM (Lag → Growth → Plateau) trained globally on all 200 curves via multi-restart Baum–Welch (8 restarts); Viterbi decoding with a monotone-path constraint ensures every curve carries all three phases |
| 7 | **Phase weighting** | Inverse-frequency weights per phase so underrepresented phases (growth ≈ 19%) receive higher loss weight during PINN training |
| 8 | **Export** | Writes five output directories per group: Augmentation, Interpolation, Normalization, Weighting, PINNs_Ready; a single global `Metadata/metadata.csv` |

**Augmentation strategy**

ABeta40 data is sparse (26 originals). Each ABeta40 curve is augmented to
produce 3 accepted replicates. For ABeta42, the 5 mutation curves are
augmented until they match the 48 wild-type curves, achieving a balanced
WT-vs-mutant split without oversampling.

**Phase occupancy after HMM** — Lag 28%, Growth 19%, Plateau 53%
(Growth is rare and heavily upweighted, directing the PINN's attention to
the mechanistically informative transition region.)

**Outputs:** `Processed_Data/` (200 curves, 0 rejected)

```bash
python Pipeline.py
# options: --input  "Sigmoid Files"  (default)
#          --output "."              (creates Processed_Data/ here)
#          --seed   20240517         (default; fully deterministic)
```

<p align="center">
  <img src="PINNs_Output/Figures/Figure06_phase_colored.png" width="650"
       alt="Phase-coloured aggregation curves">
  <br><em>Figure 6 — Normalised curves colour-coded by HMM phase label
  (blue = Lag, orange = Growth, green = Plateau).</em>
</p>

---

## Step 4 — `PINNs.py`

Trains a hybrid Physics-Informed Neural Network that simultaneously fits
the observed ThT fluorescence signal and enforces the Knowles–Meisl ODE as
a structural constraint.

### Architecture

```
Input: norm_time t ∈ [0,1]
       + experimental conditions (m₀, T, pH, seeded flag, SNR)
       + protein / mutation type embeddings

                     ┌────────────────────────────────┐
                     │   Fourier feature encoding      │  (16 frequencies)
                     │   + condition MLP               │
                     └──────────────┬─────────────────┘
                                    │
                     ┌──────────────▼─────────────────┐
                     │   Shared trunk (3 × 128)        │  tanh + residual
                     └──────────────┬─────────────────┘
              ┌──────────────────────┼────────────────────────┐
              │                      │                        │
    ┌─────────▼──────┐  ┌────────────▼───────┐  ┌────────────▼──────┐
    │ ODE head       │  │ Neural correction  │  │ Kinetic param head │
    │ predicts y(t), │  │ f_NN(y,t) absorbs  │  │ outputs k_n, k₊,  │
    │ p_aux(t)       │  │ ODE residual       │  │ k₂, n_c, n₂       │
    └────────────────┘  └────────────────────┘  └───────────────────┘
```

**ODE system (dimensionless)**
```
dy/dt  = 2·k₊·(1 − y)·p_aux  +  f_NN(y, t)
dp/dt  = k_n·(1 − y)^n_c  +  k₂·(1 − y)^n₂·y
```
where *y* is normalised aggregate mass, *p_aux* is the free-fibril
end concentration (auxiliary ODE state), and *f_NN* is a small gated
residual network that absorbs dynamics not captured by the ODE. The
gating is initialised near zero so the network starts from the pure
mechanistic model and only opens the residual pathway when the data
genuinely demands it.

**Training schedule**

1. **Adam** (8 000 epochs, lr = 1 × 10⁻³ with four milestones at ½, ¾
   decay) — learns the global landscape with gradient noise for
   regularisation
2. **SSBroyden** (up to 2 000 steps) — a quasi-Newton phase that
   tightens convergence and eliminates residual physics violations
   once the Adam solution is in the basin of the true minimum

**Loss terms**

| Term | Weight | Purpose |
|---|---|---|
| Data fit (MSE, phase-weighted) | 1.0 | Match observations |
| ODE residual on y | 0.05 | Enforce dy/dt equation |
| ODE residual on p | 0.05 | Enforce dp/dt equation |
| Boundary condition | 0.10 | y(0) ≈ 0, p(0) ≈ 0 |
| f_NN L2 regularisation | 0.01 | Keep correction small |

**Outputs:** `PINNs_Output/`

```bash
python PINNs.py
# options: --data_root  Processed_Data    (default)
#          --output_root PINNs_Output     (default)
#          --seed       42
```

---

## Results and Figures

All outputs land in `PINNs_Output/`:

```
PINNs_Output/
├── Models/
│   ├── best_model.pt          # best Adam checkpoint
│   ├── best_model_ssb.pt      # best SSBroyden checkpoint
│   └── final_model.pt         # final saved model
├── Results/
│   ├── results.json           # overall metrics + top/bottom-5 fits
│   ├── per_sample_metrics.csv # R², RMSE, kinetic params per curve
│   └── bio_group_stats.csv    # WT vs mutant statistical tests
└── Figures/
    ├── Figure01_representative_fits.png
    ├── Figure02_prediction_quality.png
    ├── Figure03_mean_aggregation.png
    ├── Figure04_mean_rate.png
    ├── Figure05_rate_difference.png
    ├── Figure06_phase_colored.png
    ├── Figure07_kinetic_distributions.png
    ├── Figure08_mutation_progression.png
    ├── Figure09_kinetic_separation.png
    ├── Figure10_correlation_heatmap.png
    ├── Figure11_pca.png
    ├── Figure12_roc.png
    ├── Figure13_physics_residual_phase.png
    ├── Figure14_ablation.png
    ├── Figure14F_bio_feature_ablation.png
    ├── Figure15_mech_vs_neural.png
    ├── Figure16_seed_stability.png
    ├── Figure17_summary.png
    ├── SuppFigure_confusion.png
    └── SuppFigure_loss_evolution.png
```

### Selected figures

<p align="center">
  <img src="PINNs_Output/Figures/Figure02_prediction_quality.png" width="600"
       alt="Prediction quality scatter">
  <br><em>Figure 2 — Predicted vs measured signal across all 200 curves
  (R² = 0.888 overall).</em>
</p>

<p align="center">
  <img src="PINNs_Output/Figures/Figure07_kinetic_distributions.png" width="600"
       alt="Distribution of kinetic parameters by group">
  <br><em>Figure 7 — Violin plots of k_n, k₊, k₂ stratified by protein
  isoform and mutation class. Aβ42 double mutants show the largest
  deviation in primary nucleation rate k_n.</em>
</p>

<p align="center">
  <img src="PINNs_Output/Figures/Figure12_roc.png" width="500"
       alt="ROC curves for classification tasks">
  <br><em>Figure 12 — ROC curves for three classification tasks
  (WT vs Mutant, Aβ40 vs Aβ42, Single vs Double mutation) derived
  solely from the learned kinetic parameters.</em>
</p>

<p align="center">
  <img src="PINNs_Output/Figures/Figure11_pca.png" width="560"
       alt="PCA of latent kinetic embeddings">
  <br><em>Figure 11 — PCA of the per-curve kinetic parameter vectors.
  Isoform and mutation class are linearly separable in this space.</em>
</p>

---

## Biological Interpretation

The `bio_group_stats.csv` file reports Mann–Whitney U tests comparing each
mutation group to its wild-type reference (`****` p<0.0001, `***` p<0.001,
`**` p<0.01, `*` p<0.05, `ns` not significant):

| Group | Feature | *p*-value | Significance |
|---|---|---|---|
| Aβ40 Single | max_slope | 5.8 × 10⁻⁴ | *** |
| Aβ40 Single | k_n | 7.9 × 10⁻³ | ** |
| Aβ42 Single | lag_time | 5.1 × 10⁻¹¹ | **** |
| Aβ42 Single | k_n | 1.5 × 10⁻¹⁰ | **** |
| Aβ42 Double | lag_time | 5.6 × 10⁻¹⁰ | **** |
| Aβ42 Double | k_n | 2.4 × 10⁻¹⁰ | **** |
| Aβ42 Double | auc | 2.6 × 10⁻¹⁰ | **** |

Elongation rate k₊ and secondary nucleation k₂ are **not** significantly
different between WT and mutant in either isoform. The mutations act
primarily through primary nucleation — a finding consistent with
structural studies showing that disease-linked mutations lower the
nucleation barrier without altering the intrinsic growth or secondary
pathway rates.

---

## Installation

```bash
pip install -r requirements.txt
```

Core dependencies: `torch`, `numpy`, `pandas`, `scipy`, `scikit-learn`,
`xgboost`, `joblib`, `matplotlib`, `selenium`, `requests`,
`webdriver-manager`.

> Step 1 (`Downloader.py`) additionally requires Chrome/Chromium and a
> matching ChromeDriver. `webdriver-manager` will download the correct
> driver automatically if Chrome is installed.

---

## Physics Background

### Knowles–Meisl model

The model describes amyloid growth as a system of coupled ODEs for
aggregate mass *M(t)* and free-fibril end concentration *P(t)*:

```
dM/dt = 2·k₊·M_free·P  +  k_n·M_free^n_c
dP/dt = k_n·M_free^n_c  +  k₂·M_free^n₂·M  −  μ·P
```

where M_free = m_total − M is the remaining monomer pool. Three rate
constants govern the process:

| Parameter | Mechanism | Typical range |
|---|---|---|
| k_n | Primary nucleation: monomers → nucleus | small (rate-limiting) |
| k₊ | Elongation: monomer addition to fibril ends | large |
| k₂ | Secondary nucleation: fibril surface → new nuclei | intermediate |
| n_c | Primary nucleation reaction order | ≈ 2–4 |
| n₂ | Secondary nucleation reaction order | ≈ 1–2 |

### Why a PINN?

Classical curve-fitting minimises a residual between model and data but
treats each curve independently, requires good starting values, and fails
when data are noisy or sparse. A PINN instead trains a neural network to
represent *m(t)* as a continuous function, evaluating the ODE residual at
collocation points via automatic differentiation. This provides:

- **Regularisation by physics**: the ODE constrains the solution space
  far more strongly than any numerical prior
- **Amortised inference**: conditions (m₀, T, pH, isoform) are model
  inputs rather than free parameters, so the network generalises across
  experimental contexts
- **Uncertainty propagation**: the neural residual f_NN(y,t) explicitly
  quantifies where the ODE explanation breaks down

### Why SSBroyden after Adam?

Adam is excellent at escaping saddle points but stalls near minima. A
quasi-Newton method (Broyden / L-BFGS family) converges quadratically
once inside a basin. The two-phase schedule uses Adam to find the basin
cheaply, then switches to SSBroyden for tight, fast convergence — the
combination is more reliable than either optimiser alone for stiff,
physics-constrained problems.

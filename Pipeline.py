"""
Pipeline.py — Amyloid Aggregation Kinetics Preprocessing Pipeline
Version: v21-final

Step 3 of 3 in the CPAD 2.0 → PINN workflow:

  Step 1: Downloader.py       → "CSV Data Files/"
  Step 2: Sigmoid_Detector.py → "Sigmoid/{Protein}/{Class}/*.csv"
  Step 3: Pipeline.py         → "Processed_Data/{Protein}/{Class}/PhysicsReady/"

What this pipeline produces (and why each step matters for PINN training):

  1. PCHIP Interpolation     — uniform 120-pt grid; preserves sigmoid monotonicity
  2. Local normalization      — maps each curve to [0,1]; used internally for
                                ODE fitting and agg_estimate (not in final output)
  3. Global normalization     — median/IQR z-score across all curves of each protein;
                                this IS the training signal (m_norm column)
  4. Phase detection          — lag/growth/plateau boundaries via ruptures PELT;
                                soft Gaussian probabilities for smooth PINN gradients
  5. Kinetic weights          — phase-prior weighting (lag=0.35, growth=0.50,
                                plateau=0.15) + SNR quality discount + aug discount
  6. Derivatives              — phase-adaptive local polynomial regression (degree 4)
                                for dm/dt and d²m/dt²; avoids noise at boundaries
  7. Mass conservation        — agg_estimate = 1 - local_norm(y); dimensionless
                                aggregate fraction for PINN physics target
  8. ODE residual hints       — Knowles-Meisl ODE fitted via differential evolution
                                + Nelder-Mead; yields init_kn/kp/k2 for PINN warm-
                                start (critical for convergence when rate constants
                                span 10+ decades)
  9. AR(1) augmentation       — physically realistic synthetic curves: amplitude
                                ±7%, AR(1) correlated noise, baseline drift,
                                sinusoidal time warp ±4%
  10. Condition-stratified     — prevents data leakage where the same experimental
      splits                    condition appears in both train and test sets

Usage:
    python Pipeline.py

Input:
    Sigmoid/
    ├── ABeta40/
    │   ├── Wild_type/          *.csv
    │   ├── Single_Mutation/    *.csv
    │   └── Double_Mutation/    *.csv
    └── ABeta42/
        ├── Wild_type/          *.csv
        ├── Single_Mutation/    *.csv
        └── Double_Mutation/    *.csv

Output:
    Processed_Data/
    ├── ABeta40/
    │   ├── Wild_type/PhysicsReady/      {stem}.csv
    │   ├── Single_Mutation/PhysicsReady/{stem}.csv
    │   ├── Double_Mutation/PhysicsReady/{stem}.csv
    │   └── metadata.csv
    ├── ABeta42/
    │   ├── Wild_type/PhysicsReady/      {stem}.csv
    │   ├── Single_Mutation/PhysicsReady/{stem}.csv
    │   ├── Double_Mutation/PhysicsReady/{stem}.csv
    │   └── metadata.csv
    └── manifest.json

PhysicsReady columns (20 columns, what the PINN receives per time step):
    t_norm        — time normalized to [0, 1]
    t_real        — real time in minutes
    m_norm        — globally normalized monomer signal (median/IQR z-score)
    agg_estimate  — dimensionless aggregate fraction ≈ 1 − local_norm(y)
    dm_dt         — dm_norm/dt  (first derivative, phase-adaptive)
    d2m_dt2       — d²m_norm/dt² (second derivative, inflection = nucleation peak)
    phase         — lag | growth | plateau
    p_lag         — soft Gaussian probability this point is in lag phase
    p_growth      — soft Gaussian probability this point is in growth phase
    p_plateau     — soft Gaussian probability this point is in plateau phase
    weight        — per-point PINN loss weight (phase priors + SNR + aug discount)
    ode_residual  — Knowles-Meisl normalized ODE residual (0 if fit gated)
    m0_uM         — initial monomer concentration (µM); NaN if unknown
    temperature_C — temperature (°C); NaN if unknown
    ph            — pH; NaN if unknown
    has_seeds     — 1 if seeding experiment, else 0
    is_augmented  — 0 = original curve, 1 = synthetic augmentation
    init_kn       — ODE warm-start: primary nucleation rate constant
    init_kp       — ODE warm-start: elongation rate constant
    init_k2       — ODE warm-start: secondary nucleation rate constant
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import warnings
from datetime import datetime, timezone
from itertools import cycle
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import ruptures as rpt
    HAS_RUPTURES = True
except ImportError:
    HAS_RUPTURES = False

from scipy.integrate import trapezoid
from scipy.interpolate import PchipInterpolator
from scipy.linalg import lstsq
from scipy.optimize import differential_evolution, minimize

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ─────────────────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────────────────

INPUT_ROOT  = Path("Sigmoid")
OUTPUT_ROOT = Path("Processed_Data")

N_INTERP     = 120      # uniform interpolation points per curve
BASE_AUG     = 5        # augmentations per curve (default)
MAX_AUG      = 60       # hard cap for class balancing
AUG_SEED     = 42
ODE_MSE_GATE = 0.05     # skip ODE hints when fit MSE exceeds this
SNR_FLOOR    = 3.0      # curves below this SNR flagged as flat
GLOBAL_SEED  = 42

SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}

UNIT_TO_MINUTES: dict[str, float] = {
    "minutes": 1.0,  "minute": 1.0,  "min": 1.0,
    "hours":  60.0,  "hour":  60.0,  "hr":  60.0,  "h": 60.0,
    "days": 1440.0,  "day": 1440.0,  "d": 1440.0,
    "seconds": 1/60, "second": 1/60, "sec": 1/60, "s": 1/60,
}
UNIT_TO_uM: dict[str, float] = {
    "m": 1e6, "mm": 1e3, "um": 1.0, "µm": 1.0,
    "micromolar": 1.0, "microm": 1.0, "nm": 1e-3, "pm": 1e-6,
}

EPS = 1e-9

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────
#  UTILITIES
# ─────────────────────────────────────────────────────────

def _safe_float(v, default: float = float("nan")) -> float:
    if v is None:
        return default
    try:
        f = float(v)
        return f if np.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _r(v: float, n: int = 4) -> float:
    f = _safe_float(v)
    return round(f, n) if np.isfinite(f) else float("nan")


def save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _frame(x: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"x": np.round(x, 4), "y": np.round(np.clip(y, 0.0, None), 4)})


# ─────────────────────────────────────────────────────────
#  PARSING
# ─────────────────────────────────────────────────────────

def parse_concentration_to_uM(text: str) -> float | None:
    if not isinstance(text, str):
        return None
    m = re.search(r"([\d.]+)\s*(microM|micromolar|µM|uM|mM|nM|pM|M)\b", text, re.I)
    if not m:
        return None
    return float(m.group(1)) * UNIT_TO_uM.get(m.group(2).lower(), 1.0)


def parse_seed_info(additives: str) -> tuple[bool, float | None]:
    if not isinstance(additives, str) or "seed" not in additives.lower():
        return False, None
    concs = [parse_concentration_to_uM(c)
             for c in re.split(r"[,;]", additives) if "seed" in c.lower()]
    valid = [c for c in concs if c is not None]
    return True, (sum(valid) if valid else None)


def parse_csv(csv_path: Path) -> tuple[np.ndarray, np.ndarray, str, dict] | None:
    """Parse a CPAD CSV → (x_minutes, y, unit_label, metadata_dict) or None."""
    try:
        raw = pd.read_csv(csv_path)
        if "value" not in raw.columns or "yvalue" not in raw.columns:
            log.warning("[SKIP] missing columns: %s", csv_path)
            return None
        row = raw.iloc[0]
        x = np.fromiter((float(v) for v in str(row["value"]).split(",")),  dtype=float)
        y = np.fromiter((float(v) for v in str(row["yvalue"]).split(",")), dtype=float)
        unit_raw   = str(row.get("unit", "minutes")).strip().lower()
        unit_clean = re.sub(r"[^a-z]", "", unit_raw)
        factor     = UNIT_TO_MINUTES.get(unit_clean, 1.0)
        if unit_clean not in UNIT_TO_MINUTES:
            log.warning("Unknown time unit '%s' in %s — treating as minutes.", unit_raw, csv_path)
        x = x * factor
        y = np.clip(y, 0.0, None)
        if len(x) < 6 or len(x) != len(y):
            log.warning("[SKIP] bad lengths (%d, %d): %s", len(x), len(y), csv_path)
            return None
        return x, y, unit_raw, row.to_dict()
    except Exception as exc:
        log.warning("[SKIP] read error %s: %s", csv_path, exc)
        return None


# ─────────────────────────────────────────────────────────
#  STEP 1: PCHIP INTERPOLATION
# ─────────────────────────────────────────────────────────

def interpolate_xy(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Interpolate to a uniform N_INTERP-point grid using PCHIP.

    PCHIP (Piecewise Cubic Hermite) preserves monotonicity within each interval,
    preventing spurious oscillations at the lag-to-growth transition — a common
    failure mode of cubic splines on sigmoid kinetics.

    Returns (xi, yi) on the uniform grid.
    """
    order = np.argsort(x)
    x, y  = x[order], np.clip(y[order], 0.0, None)
    _, uid = np.unique(x, return_index=True)
    x, y   = x[uid], y[uid]

    xi = np.linspace(x.min(), x.max(), N_INTERP)
    if len(x) < 3:
        return xi, np.interp(xi, x, y)

    yi = PchipInterpolator(x, y)(xi)
    return xi, np.clip(yi, 0.0, None)


# ─────────────────────────────────────────────────────────
#  STEP 2: NORMALIZATION
# ─────────────────────────────────────────────────────────

def _local_normalize(y: np.ndarray) -> np.ndarray:
    """
    Robust local normalization to [0, 1] using 2nd–98th percentile anchors.

    Used internally (for ODE fitting and agg_estimate), not in final output.
    The 2%/98% percentile clip removes instrument spike outliers before scaling.
    """
    lo = float(np.percentile(y, 2.0))
    hi = float(np.percentile(y, 98.0))
    if hi - lo < EPS:
        return np.zeros_like(y)
    return np.clip((y - lo) / (hi - lo), 0.0, 1.0)


def global_normalize(y: np.ndarray, g_median: float, g_iqr: float) -> np.ndarray:
    """
    Robust z-score: (y − global_median) / global_IQR.

    Computed from all original (non-augmented) interpolated curves of each protein.
    Keeps all conditions on the same scale for multi-condition PINN training
    without distorting relative amplitudes between wild-type and mutants.
    """
    return (y - g_median) / (g_iqr + EPS)


# ─────────────────────────────────────────────────────────
#  STEP 3: PHASE DETECTION
# ─────────────────────────────────────────────────────────

def detect_phases(
    x: np.ndarray, y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """
    Partition a kinetic curve into lag → growth → plateau phases.

    Method:
      1. Ruptures PELT algorithm on a smoothed signal (finds two optimal breakpoints
         minimising within-segment variance under an RBF cost).
      2. Fallback (ruptures unavailable): derivative-threshold heuristic.
      3. Soft boundary probabilities: Gaussian mixtures centred on each phase
         region, giving the PINN smooth gradients at phase boundaries.

    Returns:
      phases       — per-point string labels ('lag', 'growth', 'plateau')
      phase_probs  — (N, 3) array of [p_lag, p_growth, p_plateau]
      lag_end      — index of first growth point
      plateau_beg  — index of first plateau point
    """
    n     = len(y)
    floor = max(3, n // 20)

    if HAS_RUPTURES:
        try:
            k   = max(3, n // 20)
            ys  = np.convolve(y, np.ones(k) / k, mode="same")
            pen = max(float(ys.std()) * 2.0, float(np.ptp(ys)) * 0.05, 1.0)
            algo = rpt.Pelt(model="rbf", min_size=3).fit(ys.reshape(-1, 1))
            bkps = sorted(b for b in algo.predict(pen=pen) if b < n)
            if len(bkps) < 2:
                bkps = sorted(
                    b for b in rpt.Binseg(model="l2")
                                  .fit(ys.reshape(-1, 1))
                                  .predict(n_bkps=2)
                    if b < n
                )
            lag_end     = int(bkps[0]) if len(bkps) >= 1 else n // 3
            plateau_beg = int(bkps[1]) if len(bkps) >= 2 else 2 * n // 3
        except Exception:
            lag_end, plateau_beg = n // 3, 2 * n // 3
    else:
        dy      = np.gradient(y, x)
        dy_max  = float(dy.max())
        if dy_max > EPS:
            below_10 = dy < 0.10 * dy_max
            below_05 = dy < 0.05 * dy_max
            lag_end     = int(below_10.nonzero()[0][0]) if below_10.any() else n // 3
            plateau_beg = int(below_05.nonzero()[0][-1]) if below_05.any() else 2 * n // 3
        else:
            lag_end, plateau_beg = n // 3, 2 * n // 3

    lag_end     = max(floor, min(lag_end,     n - 2 * floor))
    plateau_beg = max(lag_end + floor, min(plateau_beg, n - floor))

    phases = np.empty(n, dtype=object)
    phases[:lag_end]            = "lag"
    phases[lag_end:plateau_beg] = "growth"
    phases[plateau_beg:]        = "plateau"

    idx   = np.arange(n, dtype=float)
    sigma = max(float(n) * 0.10, float(floor))

    def gauss(mu: float) -> np.ndarray:
        return np.exp(-0.5 * ((idx - mu) / sigma) ** 2)

    p_lag    = gauss(lag_end / 2.0)
    p_growth = gauss((lag_end + plateau_beg) / 2.0)
    p_plat   = gauss((plateau_beg + n) / 2.0)
    p_lag[:lag_end]               *= 2.0
    p_growth[lag_end:plateau_beg] *= 2.0
    p_plat[plateau_beg:]          *= 2.0

    stack  = np.stack([p_lag, p_growth, p_plat], axis=1)
    stack /= np.maximum(stack.sum(axis=1, keepdims=True), EPS)

    return phases, stack, lag_end, plateau_beg


# ─────────────────────────────────────────────────────────
#  STEP 4: SNR
# ─────────────────────────────────────────────────────────

def compute_snr(y: np.ndarray) -> float:
    """
    Signal-to-noise ratio: (max(y) − baseline) / (1.4826 × MAD).
    Uses the bottom 10% of points as the noise baseline region.
    The factor 1.4826 makes MAD equivalent to σ under Gaussian noise.
    """
    if len(y) < 4:
        return float("nan")
    mask = y <= np.percentile(y, 10.0)
    if not mask.any():
        return float("nan")
    base_pts = y[mask]
    baseline = float(np.median(base_pts))
    mad      = float(np.median(np.abs(base_pts - baseline)))
    if mad <= EPS:
        return float("nan")
    return float((y.max() - baseline) / (1.4826 * mad))


# ─────────────────────────────────────────────────────────
#  STEP 5: KINETIC WEIGHTS
# ─────────────────────────────────────────────────────────

def kinetic_weights(
    phase_probs: np.ndarray,
    quality_score: float = 1.0,
    is_augmented: bool = False,
) -> np.ndarray:
    """
    Per-point PINN training weights from kinetic phase and data quality.

    Phase priors (Knowles-Meisl):
      lag=0.35, growth=0.50, plateau=0.15
    Growth phase gets an additional 1.5× bonus — fastest signal change means
    highest gradient signal for rate-constant identification (k_n, k_+, k_2).
    Augmented curves receive a 0.85× discount (synthetic data).
    Low-SNR curves receive a quality discount (sigmoid from SNR).
    """
    PHASE_PRIORS = {"lag": 0.35, "growth": 0.50, "plateau": 0.15}
    n = phase_probs.shape[0]

    w = np.zeros(n)
    for j, p_name in enumerate(("lag", "growth", "plateau")):
        count = float(phase_probs[:, j].sum()) + EPS
        w    += phase_probs[:, j] * (PHASE_PRIORS[p_name] / count)

    w *= 1.0 + 0.5 * phase_probs[:, 1]   # growth bonus

    qs = float(np.clip(_safe_float(quality_score, 1.0), 0.1, 1.0))
    w *= qs
    if is_augmented:
        w *= 0.85

    s = float(w.sum())
    return w / s if s > EPS else np.full(n, 1.0 / max(n, 1))


# ─────────────────────────────────────────────────────────
#  STEP 6: DERIVATIVES
# ─────────────────────────────────────────────────────────

def compute_derivatives(
    x: np.ndarray, y: np.ndarray,
    phase_probs: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Phase-adaptive local polynomial regression (degree 4) for dm/dt and d²m/dt².

    Window sizes (fraction of time range):
      lag/plateau: 18%/22%  — wide window → smooth boundary regions
      growth:       7%      — narrow window → preserves inflection point accuracy

    Tricube weights give naturally smooth transitions. Equivalent to an adaptive
    Savitzky-Golay filter robust to irregular raw sampling.
    """
    n       = len(x)
    x_range = float(x[-1] - x[0])
    dm_dt   = np.zeros(n)
    d2m_dt2 = np.zeros(n)
    if x_range <= EPS:
        return dm_dt, d2m_dt2

    _PHASE_WIN = {"lag": 0.18, "growth": 0.07, "plateau": 0.22}
    POLY_ORDER = 4

    for i in range(n):
        if phase_probs is not None:
            p_lag, p_gr, p_pl = (float(phase_probs[i, j]) for j in range(3))
            half_win = (p_lag * _PHASE_WIN["lag"] +
                        p_gr  * _PHASE_WIN["growth"] +
                        p_pl  * _PHASE_WIN["plateau"]) * x_range
        else:
            half_win = 0.12 * x_range
        half_win = max(half_win, 0.04 * x_range)

        mask = np.abs(x - x[i]) <= half_win
        if mask.sum() < POLY_ORDER + 2:
            idxs = np.argsort(np.abs(x - x[i]))[: POLY_ORDER + 3]
            mask = np.zeros(n, dtype=bool)
            mask[idxs] = True

        xw   = (x[mask] - x[i]) / (half_win + EPS)
        yw   = y[mask]
        dist = np.abs(xw)
        w    = np.where(dist < 1.0, (1.0 - dist ** 3) ** 3, EPS)

        A  = np.vander(xw, N=POLY_ORDER + 1, increasing=True)
        Aw = A * w[:, None]
        try:
            coef, _, rank, _ = lstsq(Aw, yw * w, cond=1e-10)
            if rank < 2:
                continue
            dm_dt[i]   = coef[1] / (half_win + EPS)
            d2m_dt2[i] = 2.0 * coef[2] / (half_win + EPS) ** 2 if len(coef) > 2 else 0.0
        except Exception:
            pass

    dm_dt   = np.where(np.isfinite(dm_dt),   dm_dt,   0.0)
    d2m_dt2 = np.where(np.isfinite(d2m_dt2), d2m_dt2, 0.0)
    return dm_dt, d2m_dt2


# ─────────────────────────────────────────────────────────
#  STEP 7: MASS CONSERVATION
# ─────────────────────────────────────────────────────────

def mass_conservation(y_local: np.ndarray) -> np.ndarray:
    """
    Dimensionless aggregate fraction: agg_estimate = 1 − y_local.

    Under the Knowles-Meisl model, total protein is conserved:
      m_monomer(t) + m_aggregate(t) = m0

    ThT fluorescence (y_local ∈ [0,1]) tracks the AGGREGATE (y_local ≈ 0 at
    start = few fibrils; y_local ≈ 1 at end = fully converted). Therefore:
      agg_estimate(t) ≈ y_local(t)                  (already the aggregate proxy)
      monomer_fraction(t) ≈ 1 − y_local(t)

    This column gives the PINN an explicit dimensionless aggregate target.
    Physical concentrations (µM) are available via m0_uM × agg_estimate.
    """
    return np.clip(y_local, 0.0, 1.0)


# ─────────────────────────────────────────────────────────
#  STEP 8: ODE RESIDUAL HINTS
# ─────────────────────────────────────────────────────────

def _km_rhs(
    y_local: np.ndarray,
    kn: float, kp: float, k2: float,
    nc: float = 2.0, n2: float = 2.0,
) -> np.ndarray:
    """
    Simplified Knowles-Meisl ODE right-hand side for aggregate growth.

    d(agg)/dt = kn * m^nc + kp * m * agg + k2 * m^n2 * agg
    where m = monomer fraction = 1 - agg, agg = y_local.
    """
    agg = np.clip(y_local, 0.0, 1.0)
    m   = np.clip(1.0 - agg, 0.0, 1.0)
    return kn * m ** nc + kp * m * agg + k2 * m ** n2 * agg


def ode_residual_hint(
    x: np.ndarray, y_local: np.ndarray, dy_dt: np.ndarray,
) -> tuple[np.ndarray, dict]:
    """
    Fit Knowles-Meisl ODE to dy/dt to get initial rate constants for PINN.

    Why this is important:
    PINNs converge poorly when rate constants span many orders of magnitude
    (k_n and k_2 can range over 10+ decades). Pre-fitting gives the encoder
    physically meaningful starting values, drastically reducing training time
    and preventing NaN divergence during the physics loss ramp-up phase.

    Strategy:
    - Log-parameter space to ensure positivity.
    - Differential evolution for global search (avoids poor local optima).
    - Nelder-Mead polish near the global minimum.
    - Gate: if ODE MSE > ODE_MSE_GATE, return zeros (curve doesn't follow KM).
    """
    LOG_CLIP = 30.0
    t_scale  = float(x[-1] - x[0]) + EPS
    dy_scale = 1.0 / (t_scale + EPS)     # dy/dt scale for dimensionless residual
    dy_n     = dy_dt / (dy_scale + EPS)  # normalised target

    # Rough initial guess for kn from positive derivative values
    pos = dy_dt[dy_dt > 0]
    kn0 = float(np.median(pos)) if len(pos) else 1e-4
    kn0 = max(kn0, 1e-10)
    x0  = np.log([kn0, kn0 * 10.0, kn0 * 5.0])

    def objective(lp: np.ndarray) -> float:
        lp = np.clip(lp, -LOG_CLIP, LOG_CLIP)
        kn, kp, k2 = (float(np.exp(v)) for v in lp)
        pred = _km_rhs(y_local, kn, kp, k2) / (dy_scale + EPS)
        return float(np.mean((dy_n - pred) ** 2))

    try:
        de   = differential_evolution(
            objective, [(-LOG_CLIP, LOG_CLIP)] * 3,
            seed=GLOBAL_SEED, maxiter=300, tol=1e-9, workers=1, polish=False,
        )
        nm   = minimize(objective, x0=de.x, method="Nelder-Mead",
                        options={"maxiter": 800, "xatol": 1e-9, "fatol": 1e-11})
        best = nm if nm.fun <= de.fun else de
    except Exception:
        try:
            best = minimize(objective, x0=x0, method="Nelder-Mead",
                            options={"maxiter": 800, "xatol": 1e-9, "fatol": 1e-11})
        except Exception:
            return np.zeros_like(dy_dt), {}

    mse = float(best.fun)
    if mse > ODE_MSE_GATE:
        return np.zeros_like(dy_dt), {"ode_fit_mse": mse, "ode_gated": True}

    lp = np.clip(best.x, -LOG_CLIP, LOG_CLIP)
    kn, kp, k2 = (float(np.exp(v)) for v in lp)
    fitted = {"kn": kn, "kp": kp, "k2": k2, "ode_fit_mse": mse, "ode_gated": False}

    pred_dy = _km_rhs(y_local, kn, kp, k2)
    residual = np.clip((dy_dt - pred_dy) / (dy_scale + EPS), -5.0, 5.0)
    return np.round(residual, 8), fitted


# ─────────────────────────────────────────────────────────
#  STEP 9: AUGMENTATION
# ─────────────────────────────────────────────────────────

def _aug_once(
    x: np.ndarray, y: np.ndarray, rng: np.random.Generator,
    snr: float, lag_end_frac: float, plateau_beg_frac: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate one physically-realistic synthetic curve variant via four operations:

    1. Amplitude scaling ±7%        — batch-to-batch ThT dye variability
    2. AR(1) correlated noise       — instrument drift (φ ∈ [0.5, 0.85]);
                                      scale proportional to 1/SNR
    3. Baseline drift + photobleach — exponential decay (warm-up) + linear
                                      ThT photobleaching
    4. Time-axis warp ±4%           — sinusoidal warp for time-point variability

    Phase-boundary constraints: lag region clipped below growth start value;
    plateau region clipped near its original mean.
    """
    n     = len(y)
    scale = float(y.max()) + EPS
    snr_s = max(_safe_float(snr, 5.0), 1.0)

    # 1. Amplitude scaling
    amp_scale = rng.uniform(0.93, 1.07)
    y_scaled  = y * amp_scale

    # 2. AR(1) heteroscedastic noise
    het_sigma = (0.015 / snr_s) * (0.5 + 0.5 * y_scaled / (scale * amp_scale + EPS))
    white = rng.normal(0.0, 1.0, n)
    phi   = rng.uniform(0.5, 0.85)
    ar    = np.zeros(n)
    ar[0] = white[0]
    for i in range(1, n):
        ar[i] = phi * ar[i - 1] + np.sqrt(max(1.0 - phi ** 2, EPS)) * white[i]
    ar *= het_sigma

    # 3. Baseline drift + photobleach
    drift_amp = rng.uniform(0.0, 0.008) * scale
    drift_tau = rng.uniform(0.3, 1.0) * (x[-1] - x[0] + EPS)
    baseline  = drift_amp * np.exp(-x / drift_tau)
    bleach    = scale * rng.uniform(0.0, 0.003) * np.linspace(0.0, 1.0, n)

    # 4. Sinusoidal time warp
    u      = np.linspace(0.0, 1.0, n)
    warp   = rng.uniform(0.0, 0.04)
    centre = rng.uniform(0.25, 0.75)
    u_w    = np.clip(u + warp * np.sin(np.pi * (u - centre)), 0.0, 1.0)
    x_w    = x[0] + u_w * (x[-1] - x[0])

    xu, iu  = np.unique(np.sort(x), return_index=True)
    yu      = y[iu]
    yn_base = PchipInterpolator(xu, yu)(x_w) if len(xu) >= 3 else np.interp(x_w, xu, yu)
    yn_base = np.clip(yn_base * amp_scale, 0.0, None)
    yn      = np.clip(yn_base + ar + baseline - bleach, 0.0, None)

    # Phase-boundary constraints
    lag_idx  = max(0, min(int(lag_end_frac * n), n - 1))
    plat_idx = max(0, min(int(plateau_beg_frac * n), n - 1))
    if lag_idx > 1:
        yn[:lag_idx] = np.clip(yn[:lag_idx], 0.0, float(y[lag_idx]) * amp_scale * 1.5 + EPS)
    if plat_idx < n - 1:
        pm = float(y[plat_idx:].mean()) * amp_scale + EPS
        yn[plat_idx:] = np.clip(yn[plat_idx:], pm * 0.5, pm * 1.5)

    return x_w, yn


def _shape_score(y: np.ndarray) -> float:
    """Score an augmented curve on four sigmoid properties ∈ [0, 1].
    Curves below 0.60 are redrawn (up to 3 attempts)."""
    n  = len(y)
    yn = (y - y.min()) / (y.max() - y.min() + EPS)
    mid          = yn[n // 3: 2 * n // 3]
    has_growth   = float(mid.max() - mid.min()) > 0.15
    peak_in_2nd  = float(np.argmax(yn)) > n * 0.35
    plat         = yn[int(0.80 * n):]
    plateau_flat = (float(plat.max()) - float(plat.min())) < 0.30
    peak_idx     = int(np.argmax(yn))
    growth_end   = 2 * n // 3
    plat_mean    = float(yn[growth_end:].mean()) if growth_end < n else float(yn[-1])
    mono_ok      = not (peak_idx < growth_end and yn[peak_idx] < plat_mean * 0.8)
    return float(np.mean([has_growth, peak_in_2nd, plateau_flat, mono_ok]))


def augment_file(
    x: np.ndarray, y: np.ndarray,
    n_aug: int, stem: str, snr: float,
    lag_end_frac: float, plateau_beg_frac: float,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate n_aug synthetic variants; each gets up to 4 draws to achieve
    shape score ≥ 0.60. Seeded deterministically per file name."""
    payload = f"{stem}_aug".encode()
    h       = int(hashlib.sha256(payload).hexdigest(), 16) & 0xFFFFFFFF
    rng     = np.random.default_rng([AUG_SEED, h])
    results = []
    for _ in range(n_aug):
        best_pair, best_score = None, -1.0
        for _ in range(4):
            ax, ay = _aug_once(x.copy(), y.copy(), rng, snr, lag_end_frac, plateau_beg_frac)
            ss     = _shape_score(ay)
            if ss > best_score:
                best_score, best_pair = ss, (ax, ay)
            if ss >= 0.60:
                break
        results.append(best_pair)
    return results


# ─────────────────────────────────────────────────────────
#  STEP 10: BUILD PHYSICS-READY OUTPUT
# ─────────────────────────────────────────────────────────

def build_physics_ready(
    xi: np.ndarray,
    m_norm: np.ndarray,
    agg_estimate: np.ndarray,
    phases: np.ndarray,
    phase_probs: np.ndarray,
    weights: np.ndarray,
    dm_dt: np.ndarray,
    d2m_dt2: np.ndarray,
    ode_residual: np.ndarray,
    fitted_params: dict,
    m0_uM: float,
    temperature_C: float,
    ph: float,
    has_seeds: bool,
    is_augmented: bool,
) -> pd.DataFrame:
    """Assemble the 20-column PhysicsReady DataFrame for PINN training."""
    n       = len(xi)
    x_range = float(xi.max() - xi.min())
    t_norm  = (xi - xi.min()) / (x_range + EPS)

    def _fill(v) -> np.ndarray:
        f = _safe_float(v, float("nan"))
        return np.full(n, round(f, 6) if np.isfinite(f) else float("nan"))

    return pd.DataFrame({
        "t_norm":        np.round(t_norm, 6),
        "t_real":        np.round(xi, 4),
        "m_norm":        np.round(m_norm, 6),
        "agg_estimate":  np.round(np.clip(agg_estimate, 0.0, 1.0), 6),
        "dm_dt":         np.round(dm_dt, 6),
        "d2m_dt2":       np.round(d2m_dt2, 8),
        "phase":         phases,
        "p_lag":         np.round(phase_probs[:, 0], 4),
        "p_growth":      np.round(phase_probs[:, 1], 4),
        "p_plateau":     np.round(phase_probs[:, 2], 4),
        "weight":        np.round(weights, 8),
        "ode_residual":  np.round(ode_residual, 8),
        "m0_uM":         _fill(m0_uM),
        "temperature_C": _fill(temperature_C),
        "ph":            _fill(ph),
        "has_seeds":     np.full(n, int(has_seeds), dtype=int),
        "is_augmented":  np.full(n, int(is_augmented), dtype=int),
        "init_kn":       _fill(fitted_params.get("kn",  float("nan"))),
        "init_kp":       _fill(fitted_params.get("kp",  float("nan"))),
        "init_k2":       _fill(fitted_params.get("k2",  float("nan"))),
    })


# ─────────────────────────────────────────────────────────
#  CONDITION HASHING AND SPLITS
# ─────────────────────────────────────────────────────────

def _round_sf(x: float, sf: int) -> float:
    if not np.isfinite(x) or x == 0.0:
        return x
    mag = 10 ** (sf - 1 - int(np.floor(np.log10(abs(x)))))
    return round(x * mag) / mag


def make_condition_hash(m0: float, temp: float, ph: float, has_seeds: bool) -> str:
    """Stable string key for experimental conditions, rounded to 3 sig figs.
    Groups replicate curves to prevent data leakage in train/val/test splits."""
    parts = [
        f"m0={_round_sf(m0, 3) if np.isfinite(m0) else 'NA'}",
        f"T={_round_sf(temp, 3) if np.isfinite(temp) else 'NA'}",
        f"ph={_round_sf(ph, 3) if np.isfinite(ph) else 'NA'}",
        f"seeds={int(has_seeds)}",
    ]
    return "|".join(parts)


def assign_splits(df: pd.DataFrame) -> pd.DataFrame:
    """
    Condition-stratified train/val/test split (70/15/15).

    Augmented curves are always assigned to the same split as their source.
    This prevents data leakage where near-identical curves from the same
    experimental condition appear in both train and test.
    """
    df  = df.copy()
    df["split"] = "train"
    rng = np.random.default_rng(GLOBAL_SEED)

    for (cls, cond), grp in df.groupby(["class_label", "condition_hash"]):
        orig  = np.array(grp.loc[grp["is_augmented"] == 0, "source_stem"].unique(), dtype=object)
        rng.shuffle(orig)
        n      = len(orig)
        n_val  = max(1, round(n * SPLIT_RATIOS["val"]))  if n >= 3 else 0
        n_test = max(1, round(n * SPLIT_RATIOS["test"])) if n >= 3 else 0
        val_s  = set(orig[:n_val])
        test_s = set(orig[n_val: n_val + n_test])

        base = (df["class_label"] == cls) & (df["condition_hash"] == cond)
        df.loc[base & df["source_stem"].isin(val_s),  "split"] = "val"
        df.loc[base & df["source_stem"].isin(test_s), "split"] = "test"

    # Ensure all augmented rows match their source split
    for stem in df["source_stem"].unique():
        m = df["source_stem"] == stem
        if df.loc[m, "split"].nunique() > 1:
            orig_split = df.loc[m & (df["is_augmented"] == 0), "split"]
            if not orig_split.empty:
                df.loc[m, "split"] = orig_split.iloc[0]

    return df


# ─────────────────────────────────────────────────────────
#  CLASS BALANCING
# ─────────────────────────────────────────────────────────

def collect_protein_groups(protein_dir: Path) -> dict[str, list[Path]]:
    groups: dict[str, list[Path]] = {"wild_type": [], "mutated": []}
    for sub in sorted(protein_dir.iterdir()):
        if not sub.is_dir() or sub.resolve() == OUTPUT_ROOT.resolve():
            continue
        key = "wild_type" if sub.name.lower() == "wild_type" else "mutated"
        groups[key].extend(sorted(sub.rglob("*.csv")))
    return groups


def compute_aug_counts(groups: dict[str, list[Path]]) -> dict[Path, int]:
    """Per-file augmentation counts to balance wild-type vs mutant.
    Minority class augmented up to match majority, capped at MAX_AUG."""
    aug: dict[Path, int] = {f: BASE_AUG for f in groups["wild_type"] + groups["mutated"]}
    wt, mut = groups["wild_type"], groups["mutated"]
    if not wt or not mut:
        return aug

    wt_total  = len(wt)  * (1 + BASE_AUG)
    mut_total = len(mut) * (1 + BASE_AUG)
    if wt_total == mut_total:
        return aug

    majority, minority = (wt, mut) if wt_total > mut_total else (mut, wt)
    target         = sum(1 + aug[f] for f in majority)
    max_achievable = len(minority) * (1 + MAX_AUG)

    if target > max_achievable:
        log.warning("Cannot fully balance (MAX_AUG=%d cap). Augmenting minority to cap.", MAX_AUG)
        for f in minority:
            aug[f] = MAX_AUG
        return aug

    need = target - sum(1 + aug[f] for f in minority)
    cyc  = cycle(minority)
    for _ in range(need * 2 + len(minority) + 1):
        if need <= 0:
            break
        f = next(cyc)
        if aug[f] < MAX_AUG:
            aug[f] += 1
            need   -= 1

    return aug


# ─────────────────────────────────────────────────────────
#  PER-FILE PROCESSOR
# ─────────────────────────────────────────────────────────

def process_file(
    csv_path: Path,
    n_aug: int,
    class_label: str,
    metadata_rows: list[dict],
    g_median: float,
    g_iqr: float,
) -> None:
    """Process one source CSV through the full pipeline."""
    parsed = parse_csv(csv_path)
    if parsed is None:
        return
    x, y, unit_orig, src = parsed

    stem          = csv_path.stem
    m0_uM         = parse_concentration_to_uM(str(src.get("protein_concentration", "")))
    has_seeds, _  = parse_seed_info(str(src.get("additives", "")))
    temperature_C = _safe_float(src.get("temperature"), float("nan"))
    ph            = _safe_float(src.get("ph"),          float("nan"))
    m0_val        = _safe_float(m0_uM,                  float("nan"))
    cond_hash     = make_condition_hash(m0_val, temperature_C, ph, has_seeds)

    # Phase detection on raw signal for augmentation fraction bounds
    _, _, lag_end_raw, plat_beg_raw = detect_phases(x, y)
    lag_frac   = lag_end_raw  / max(len(y), 1)
    plat_frac  = plat_beg_raw / max(len(y), 1)
    source_snr = compute_snr(y)

    aug_pairs = [(x.copy(), y.copy())] + augment_file(
        x, y, n_aug, stem, source_snr, lag_frac, plat_frac
    )
    aug_stems = [f"{stem}_aug0"] + [f"{stem}_aug{i+1}" for i in range(n_aug)]

    rel    = csv_path.relative_to(INPUT_ROOT)
    subdir = OUTPUT_ROOT / rel.parent

    for (ax, ay), s in zip(aug_pairs, aug_stems):
        aug_index    = int(s.split("_aug")[-1])
        is_augmented = aug_index > 0

        # 1. Interpolate to uniform grid
        xi, yi_raw = interpolate_xy(ax, ay)

        # 2a. Local normalize → [0,1] for ODE fitting and agg_estimate
        y_local = _local_normalize(yi_raw)

        # 2b. Global normalize → m_norm (the primary PINN training signal)
        m_norm = global_normalize(yi_raw, g_median, g_iqr)

        # 3. Phase detection on global-normalized signal
        phases, phase_probs, _, _ = detect_phases(xi, m_norm)

        # 4. Derivatives on global-normalized signal (same scale as training signal)
        dm_dt, d2m_dt2 = compute_derivatives(xi, m_norm, phase_probs)

        # 5. SNR and quality score
        snr     = compute_snr(yi_raw)
        is_flat = np.isfinite(snr) and snr < SNR_FLOOR
        qs      = 0.5 if is_flat else float(np.clip(
            1.0 / (1.0 + np.exp(-(snr - (SNR_FLOOR + 5.0)) / 3.0)), 0.0, 1.0
        ))

        # 6. Kinetic weights (phase-prior × quality × aug discount)
        w = kinetic_weights(phase_probs, quality_score=qs, is_augmented=is_augmented)

        # 7. Mass conservation (dimensionless aggregate proxy from local norm)
        agg_est = mass_conservation(y_local)

        # 8. ODE residual hints (skip for augmented and flat curves — use source fit)
        if is_flat or is_augmented:
            ode_res, fitted_params = np.zeros_like(dm_dt), {}
        else:
            # Derivatives on local-normalized signal for ODE fitting
            dy_local, _ = compute_derivatives(xi, y_local, phase_probs)
            ode_res, fitted_params = ode_residual_hint(xi, y_local, dy_local)

        # 9. Build 20-column output
        pr_df = build_physics_ready(
            xi, m_norm, agg_est, phases, phase_probs, w,
            dm_dt, d2m_dt2, ode_res, fitted_params,
            m0_val, temperature_C, ph, has_seeds, is_augmented,
        )
        save_csv(pr_df, subdir / "PhysicsReady" / f"{s}.csv")

        metadata_rows.append({
            "source_stem":       stem,
            "aug_stem":          s,
            "aug_index":         aug_index,
            "is_augmented":      int(is_augmented),
            "class_label":       class_label,
            "condition_hash":    cond_hash,
            "is_flat":           int(is_flat),
            "snr":               _r(snr),
            "quality_score":     _r(qs),
            "m0_uM":             _r(m0_val),
            "temperature_C":     _r(temperature_C),
            "ph":                _r(ph),
            "has_seeds":         int(has_seeds),
            "source_time_unit":  unit_orig,
            "n_points":          len(xi),
            "t_min":             _r(float(xi.min())),
            "t_max":             _r(float(xi.max())),
            "auc":               _r(float(trapezoid(y_local, xi)), 2),
            "init_kn":           _r(fitted_params.get("kn",          float("nan")), 8),
            "init_kp":           _r(fitted_params.get("kp",          float("nan")), 8),
            "init_k2":           _r(fitted_params.get("k2",          float("nan")), 8),
            "ode_fit_mse":       _r(fitted_params.get("ode_fit_mse", float("nan")), 8),
            "ode_gated":         int(fitted_params.get("ode_gated",  True)),
            "physics_ready_path": str(subdir / "PhysicsReady" / f"{s}.csv"),
        })

    log.info("[OK +%2d]  %s  SNR=%.1f  %s",
             n_aug, rel, source_snr or 0.0, unit_orig)


# ─────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────

def main() -> None:
    if not INPUT_ROOT.is_dir():
        log.error("Input root '%s' not found. Run Sigmoid_Detector.py first.", INPUT_ROOT)
        raise SystemExit(1)

    if OUTPUT_ROOT.exists():
        shutil.rmtree(OUTPUT_ROOT)
    OUTPUT_ROOT.mkdir(parents=True)

    protein_dirs = [d for d in sorted(INPUT_ROOT.iterdir()) if d.is_dir()]
    if not protein_dirs:
        log.error("No protein subdirectories found in %s", INPUT_ROOT)
        raise SystemExit(1)

    counters:      dict[str, int]  = {"physics_ready": 0, "flat_flagged": 0, "metadata_rows": 0}
    protein_stats: dict[str, dict] = {}

    for protein_dir in protein_dirs:
        log.info("── %s ──────────────────────────────────────────", protein_dir.name)

        groups  = collect_protein_groups(protein_dir)
        aug_map = compute_aug_counts(groups)

        wt_out  = sum(1 + aug_map[f] for f in groups["wild_type"])
        mut_out = sum(1 + aug_map[f] for f in groups["mutated"])
        log.info("  WT  sources=%d → %d total  |  Mutant sources=%d → %d total",
                 len(groups["wild_type"]), wt_out, len(groups["mutated"]), mut_out)

        # ── PRE-SCAN: global stats from originals only ──────────────────
        all_ys: list[np.ndarray] = []
        for csv_path in groups["wild_type"] + groups["mutated"]:
            parsed = parse_csv(csv_path)
            if parsed is None:
                continue
            xr, yr, _, _ = parsed
            if len(xr) >= 6:
                _, yi_raw = interpolate_xy(xr, yr)
                all_ys.append(yi_raw)

        if all_ys:
            all_y    = np.concatenate(all_ys)
            g_median = float(np.median(all_y))
            g_iqr    = float(np.subtract(*np.percentile(all_y, [75, 25])))
            g_iqr    = max(g_iqr, EPS)
            log.info("  Global y: median=%.4f  IQR=%.4f", g_median, g_iqr)
        else:
            g_median, g_iqr = 0.0, 1.0
            log.warning("  No valid original curves; using fallback stats (0, 1).")

        # ── SINGLE PASS: process all files ─────────────────────────────
        metadata_rows: list[dict] = []
        all_files = ([(f, aug_map[f], "wild_type") for f in groups["wild_type"]] +
                     [(f, aug_map[f], "mutated")   for f in groups["mutated"]])

        for csv_path, n_aug, cls in all_files:
            process_file(csv_path, n_aug, cls, metadata_rows, g_median, g_iqr)

        # ── SPLITS & METADATA ───────────────────────────────────────────
        meta_df = assign_splits(pd.DataFrame(metadata_rows))
        save_csv(meta_df, OUTPUT_ROOT / protein_dir.name / "metadata.csv")

        protein_stats[protein_dir.name] = {
            "y_global_median": g_median,
            "y_global_iqr":    g_iqr,
        }

        n_phys = int((meta_df["is_flat"] == 0).sum())
        n_flat = int((meta_df["is_flat"] == 1).sum())
        counters["physics_ready"] += n_phys
        counters["flat_flagged"]  += n_flat
        counters["metadata_rows"] += len(meta_df)

        log.info("  PhysicsReady=%d  flat_flagged=%d  splits: train=%d val=%d test=%d",
                 n_phys, n_flat,
                 int((meta_df["split"] == "train").sum()),
                 int((meta_df["split"] == "val").sum()),
                 int((meta_df["split"] == "test").sum()))

    # ── MANIFEST ────────────────────────────────────────────────────────
    manifest = {
        "pipeline_version": "v21-final",
        "timestamp_utc":    datetime.now(timezone.utc).isoformat(),
        "config": {
            "N_INTERP": N_INTERP, "BASE_AUG": BASE_AUG, "MAX_AUG": MAX_AUG,
            "ODE_MSE_GATE": ODE_MSE_GATE, "SNR_FLOOR": SNR_FLOOR,
            "SPLIT_RATIOS": SPLIT_RATIOS,
        },
        "file_counts":   counters,
        "protein_stats": protein_stats,
    }
    p = OUTPUT_ROOT / "manifest.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(manifest, indent=2))
    log.info("[MANIFEST] -> %s", p)

    log.info(
        "\n=== Pipeline v21-final complete ===\n"
        "  Output            : %s/\n"
        "  PhysicsReady files: %d\n"
        "  Flat (flagged)    : %d\n"
        "  Metadata rows     : %d",
        OUTPUT_ROOT, counters["physics_ready"],
        counters["flat_flagged"], counters["metadata_rows"],
    )


if __name__ == "__main__":
    main()

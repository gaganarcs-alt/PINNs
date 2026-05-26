"""
Pipeline.py — Amyloid Aggregation Kinetics Preprocessing Pipeline
Version: v19-clean

Step 3 of 3 in the CPAD 2.0 → PINN workflow:

  Step 1: Downloader.py       → "CSV Data Files/"
  Step 2: Sigmoid_Detector.py → "Sigmoid/{Protein}/{Class}/*.csv"
  Step 3: Pipeline.py         → "Processed_Data/{Protein}/{Class}/PhysicsReady/"

What this pipeline does (and nothing more):
  1. Parse raw CPAD CSV format (comma-separated x, y arrays)
  2. Interpolate to a uniform 120-point time grid (PCHIP)
  3. Normalize locally (robust 2nd–98th percentile)
  4. Detect three kinetic phases (lag → growth → plateau)
  5. Compute per-point kinetic training weights
  6. Augment with physically-realistic synthetic variants (AR noise + amplitude + time warp)
  7. Estimate aggregated fraction (mass conservation: agg = m0 − m)
  8. Compute ODE residual hints for PINN parameter warm-start
  9. Assemble PhysicsReady output (21-column DataFrame per curve)
  10. Apply global normalization across all curves of each protein
  11. Assign condition-stratified train/val/test splits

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
        └── Single_Mutation/    *.csv

Output:
    Processed_Data/
    ├── ABeta40/
    │   ├── Wild_type/PhysicsReady/     {stem}.csv
    │   ├── Single_Mutation/PhysicsReady/{stem}.csv
    │   └── metadata.csv
    ├── ABeta42/
    │   ├── Wild_type/PhysicsReady/     {stem}.csv
    │   └── metadata.csv
    └── manifest.json

PhysicsReady columns (what the PINN receives per time step):
    t_norm          — time normalized to [0, 1]
    t_real          — real time in minutes
    m_real          — local-normalized monomer signal [0, 1]
    agg_estimate    — estimated aggregated fraction (m0 − m)
    dm_dt           — dMonomer/dt  (first derivative)
    d2m_dt2         — d²Monomer/dt² (second derivative)
    phase           — lag | growth | plateau
    p_lag           — soft probability this point is in lag phase
    p_growth        — soft probability this point is in growth phase
    p_plateau       — soft probability this point is in plateau phase
    weight          — per-point kinetic training weight for PINN loss
    ode_residual    — normalized ODE residual (Knowles-Meisl fit)
    m0_uM           — initial monomer concentration (µM)
    temperature_C   — temperature (°C)
    ph              — pH
    m_global        — globally normalized signal (median/IQR z-score)
    is_augmented    — 0 = original curve, 1 = synthetic augmentation
    init_kn         — ODE warm-start: primary nucleation rate
    init_kp         — ODE warm-start: elongation rate
    init_k2         — ODE warm-start: secondary nucleation rate
    ode_fit_mse     — ODE fit quality (lower = better initialization)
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
from scipy.optimize import curve_fit, differential_evolution, minimize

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
ODE_MSE_GATE = 0.05     # discard ODE hints with MSE above this
SNR_FLOOR    = 3.0      # curves below this SNR are flagged flat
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
    """Parse a concentration string such as '33 microM' or '5 mM' → µM."""
    if not isinstance(text, str):
        return None
    m = re.search(r"([\d.]+)\s*(microM|micromolar|µM|uM|mM|nM|pM|M)\b", text, re.I)
    if not m:
        return None
    return float(m.group(1)) * UNIT_TO_uM.get(m.group(2).lower(), 1.0)


def parse_seed_info(additives: str) -> tuple[bool, float | None]:
    """Check whether seeds are present and parse their concentration."""
    if not isinstance(additives, str) or "seed" not in additives.lower():
        return False, None
    concs = [parse_concentration_to_uM(c)
             for c in re.split(r"[,;]", additives) if "seed" in c.lower()]
    valid = [c for c in concs if c is not None]
    return True, (sum(valid) if valid else None)


def parse_xy(row: pd.Series) -> tuple[np.ndarray, np.ndarray, str]:
    """
    Parse CPAD row: comma-separated arrays in 'value' (time) and 'yvalue' (fluorescence).
    Returns (x_minutes, y, unit_label).
    """
    x = np.fromiter((float(v) for v in str(row["value"]).split(",")),  dtype=float)
    y = np.fromiter((float(v) for v in str(row["yvalue"]).split(",")), dtype=float)
    unit_raw   = str(row.get("unit", "minutes")).strip().lower()
    unit_clean = re.sub(r"[^a-z]", "", unit_raw)
    factor     = UNIT_TO_MINUTES.get(unit_clean, 1.0)
    if unit_clean not in UNIT_TO_MINUTES:
        log.warning("Unknown time unit '%s' — treating as minutes.", unit_raw)
    return x * factor, y, unit_raw


# ─────────────────────────────────────────────────────────
#  STEP 1: INTERPOLATION
# ─────────────────────────────────────────────────────────

def interpolate_xy(x: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    """
    Interpolate (x, y) to a uniform N_INTERP-point grid using PCHIP.

    PCHIP (Piecewise Cubic Hermite Interpolating Polynomial) preserves
    monotonicity within each interval — critical for sigmoidal kinetics
    where spurious oscillations at the lag-to-growth boundary must be avoided.

    Ref: Fritsch & Carlson (1980), SIAM J. Numer. Anal. 17(2), 238-246.
    """
    order = np.argsort(x)
    x, y  = x[order], np.clip(y[order], 0.0, None)
    _, uid = np.unique(x, return_index=True)
    x, y   = x[uid], y[uid]

    if len(x) < 3:
        xi = np.linspace(x.min(), x.max(), N_INTERP)
        return _frame(xi, np.interp(xi, x, y))

    xi = np.linspace(x.min(), x.max(), N_INTERP)
    yi = PchipInterpolator(x, y)(xi)
    return _frame(xi, np.clip(yi, 0.0, None))


# ─────────────────────────────────────────────────────────
#  STEP 2: NORMALIZATION
# ─────────────────────────────────────────────────────────

def normalize_xy(df: pd.DataFrame) -> pd.DataFrame:
    """
    Local robust normalization: maps y to [0, 1] using 2nd and 98th percentile anchors.

    Why 2nd/98th instead of min/max:
    ThT fluorescence has single-point outliers (photobleaching spikes, instrument
    noise at start or end). Min/max would let one spike dominate the scale.
    Clipping at 2%/98% removes 2% of extremes at each end before scaling.

    Ref: Virtanen et al. (2020), SciPy — scipy.stats.scoreatpercentile
    """
    y = df["y"].values.astype(float)
    lo = float(np.percentile(y, 2.0))
    hi = float(np.percentile(y, 98.0))
    if hi - lo < EPS:
        return _frame(df["x"].values, np.zeros_like(y))
    return _frame(df["x"].values, np.clip((y - lo) / (hi - lo), 0.0, 1.0))


def global_normalize(y: np.ndarray, g_median: float, g_iqr: float) -> np.ndarray:
    """
    Robust z-score: (y − global_median) / global_IQR.

    Needed when training a single PINN on multiple proteins and conditions.
    Keeps all curves on the same scale without distorting relative amplitudes.
    Uses median and IQR (resistant to outliers) rather than mean and std.

    Ref: Hampel (1974), Applied Statistics — robust location/scale estimation
    """
    return (y - g_median) / (g_iqr + EPS)


# ─────────────────────────────────────────────────────────
#  STEP 3: PHASE DETECTION
# ─────────────────────────────────────────────────────────

def detect_phases(
    x: np.ndarray, y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """
    Partition the kinetic curve into lag → growth → plateau phases.

    Method:
    1. Changepoint detection via PELT algorithm (ruptures library) on a lightly
       smoothed signal. PELT finds the optimal two breakpoints that minimize
       within-segment variance.
    2. If ruptures is unavailable, falls back to a derivative-based heuristic:
       lag ends where dy/dt first exceeds 10% of its maximum; growth ends
       where dy/dt falls below 5%.
    3. Soft boundary probabilities computed as normalized Gaussian mixtures
       centred on each phase — gives the PINN smooth gradients at boundaries.

    Returns:
        phases       — per-point string labels ('lag', 'growth', 'plateau')
        phase_probs  — (N, 3) array of [p_lag, p_growth, p_plateau]
        lag_end      — index where lag ends (first growth point)
        plateau_beg  — index where growth ends (first plateau point)

    Ref: Truong et al. (2020), Signal Processing — ruptures changepoint detection
         Knowles et al. (2009), Science 326, 1533-1537
    """
    n     = len(y)
    floor = max(3, n // 20)

    if HAS_RUPTURES:
        try:
            k_smooth = max(3, n // 20)
            ys  = np.convolve(y, np.ones(k_smooth) / k_smooth, mode="same")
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
        dy = np.gradient(y, x)
        dy_max = float(dy.max())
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

    # Soft phase probabilities — Gaussian mixture centred on each region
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
#  STEP 4: KINETIC WEIGHTS
# ─────────────────────────────────────────────────────────

def kinetic_weights(
    phase_probs: np.ndarray,
    quality_score: float = 1.0,
    is_augmented: bool = False,
) -> np.ndarray:
    """
    Per-point training weights based on kinetic phase and data quality.

    Design principles:
    - The growth phase is the most informative for rate-constant identification
      (fastest signal change → highest gradient signal for k_n, k_+, k_2).
    - Lag and plateau provide boundary conditions only.
    - Phase priors: lag=0.35, growth=0.50, plateau=0.15 (from Knowles-Meisl).
    - Growth points receive an additional 1.5× bonus.
    - Quality discount: curves with lower SNR contribute less.
    - Augmented curves receive a 0.85× discount (synthetic data).

    Ref: Meisl et al. (2016), Nature Protocols 11, 252-272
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
#  STEP 5: SNR AND QUALITY
# ─────────────────────────────────────────────────────────

def compute_snr(y: np.ndarray) -> float:
    """
    Signal-to-noise ratio: (max(y) − baseline) / (1.4826 × MAD).

    Uses the bottom 10% of points as the noise baseline. The factor
    1.4826 makes MAD consistent with σ under Gaussian noise.

    Ref: Rousseeuw & Croux (1993), JASA — robust scale estimation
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
#  STEP 6: DERIVATIVES
# ─────────────────────────────────────────────────────────

def compute_derivatives(
    x: np.ndarray, y: np.ndarray,
    phase_probs: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Phase-aware local polynomial regression for dm/dt and d²m/dt².

    At each point i, a tricube-weighted polynomial of degree 4 is fitted
    to neighbors within a phase-adaptive window:
        lag/plateau: 18% / 22% of the time range  (wide → smoother)
        growth:      7% of the time range          (narrow → preserves inflection)

    Why not np.gradient?
    np.gradient amplifies noise at discontinuities (phase boundaries).
    Local polynomial regression is equivalent to an adaptive Savitzky-Golay
    filter and naturally handles irregular sampling.

    Ref: Savitzky & Golay (1964), Analytical Chemistry 36(8), 1627-1639
         Cleveland (1979), JASA — locally weighted regression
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

def mass_conservation(y: np.ndarray, m0_uM: float | None) -> np.ndarray:
    """
    Estimate aggregated fraction: agg(t) = m0 − m(t).

    Under the Knowles-Meisl model, monomer converts to fibril while
    total protein mass is conserved: m0 = m_monomer(t) + m_aggregate(t).
    This gives the PINN an explicit aggregate target without requiring
    separate DLS or AFM measurements.

    If m0 is unknown, uses max(y) as a proxy (monomer starts fully soluble).

    Ref: Knowles et al. (2009), Science 326, 1533-1537
    """
    m0 = _safe_float(m0_uM, float("nan"))
    if not np.isfinite(m0) or m0 <= 0.0:
        m0 = float(y.max()) + EPS
    return np.clip(m0 - y, 0.0, None)


# ─────────────────────────────────────────────────────────
#  STEP 8: ODE RESIDUAL HINTS
# ─────────────────────────────────────────────────────────

def _aggregation_rhs(
    m: np.ndarray, m0: float,
    kn: float, kp: float, k2: float, kb: float, kfrag: float,
    nc: float = 2.0, n2: float = 2.0,
) -> np.ndarray:
    """Knowles-Meisl aggregation ODE right-hand side."""
    m_s = np.clip(m, 0.0, None)
    M   = np.clip(m0 - m_s, 0.0, None)
    return (kn * m_s ** nc + kp * m_s * M + k2 * m_s ** n2 * M
            + kfrag * M - kb * m_s)


def ode_residual_hint(
    x: np.ndarray, y: np.ndarray,
    dm_dt: np.ndarray, m0_uM: float | None,
) -> tuple[np.ndarray, dict]:
    """
    Fit the Knowles-Meisl ODE to dm/dt to get initial rate constants for PINN.

    Why this matters:
    PINNs converge to local optima when rate constants span many orders of
    magnitude (k_n and k_2 can range over 10+ decades). Pre-fitting gives the
    encoder physically meaningful starting values, dramatically reducing training
    time and the risk of NaN divergence during the physics loss ramp-up phase.

    Optimization strategy:
    - Log-parameter space (ensures positivity for all rate constants).
    - Differential evolution for global search (avoids poor local optima).
    - Nelder-Mead polish (converges rapidly near the global minimum).

    If the ODE MSE exceeds ODE_MSE_GATE (curve does not follow Knowles-Meisl),
    the residual is set to zero and the fitted params are returned as NaN.
    This typically happens for very short lag phases or non-standard kinetics.

    Ref: Meisl et al. (2016), Nature Protocols 11, 252-272
         Storn & Price (1997), J. Global Optimization — differential evolution
    """
    LOG_CLIP = 30.0
    m0 = _safe_float(m0_uM, float("nan"))
    if not np.isfinite(m0) or m0 <= 0.0:
        m0 = float(y.max()) + EPS

    t_scale  = float(x[-1] - x[0]) + EPS
    dm_scale = m0 / (t_scale + EPS)
    y_n      = y / (m0 + EPS)
    dM_n     = dm_dt / (dm_scale + EPS)

    pos_dm = dm_dt[dm_dt > 0]
    kn0    = float(np.median(pos_dm)) / (m0 ** 2 + EPS) if len(pos_dm) else 1e-4
    kn0    = max(kn0, 1e-10)
    x0_log = np.log([kn0, kn0 * 10, kn0 * 5, kn0 * 0.1, kn0 * 0.01])

    def objective(lp: np.ndarray) -> float:
        lp = np.clip(lp, -LOG_CLIP, LOG_CLIP)
        kn, kp, k2, kb, kf = (float(np.exp(v)) for v in lp)
        pred = _aggregation_rhs(y_n * m0, m0, kn, kp, k2, kb, kf) / (dm_scale + EPS)
        return float(np.mean((dM_n - pred) ** 2))

    try:
        de  = differential_evolution(objective, [(-LOG_CLIP, LOG_CLIP)] * 5,
                                     seed=GLOBAL_SEED, maxiter=300, tol=1e-9,
                                     workers=1, polish=False)
        nm  = minimize(objective, x0=de.x, method="Nelder-Mead",
                       options={"maxiter": 800, "xatol": 1e-9, "fatol": 1e-11})
        best = nm if nm.fun <= de.fun else de
    except Exception:
        try:
            best = minimize(objective, x0=x0_log, method="Nelder-Mead",
                            options={"maxiter": 800, "xatol": 1e-9, "fatol": 1e-11})
        except Exception:
            return np.zeros_like(dm_dt), {}

    mse = float(best.fun)
    if mse > ODE_MSE_GATE:
        return np.zeros_like(dm_dt), {"ode_fit_mse": mse, "ode_gated": True}

    lp = np.clip(best.x, -LOG_CLIP, LOG_CLIP)
    kn, kp, k2, kb, kf = (float(np.exp(v)) for v in lp)
    fitted   = {"kn": kn, "kp": kp, "k2": k2, "kb": kb, "kfrag": kf,
                "ode_fit_mse": mse, "ode_gated": False}
    residual = np.clip((dm_dt - _aggregation_rhs(y, m0, kn, kp, k2, kb, kf)) / (dm_scale + EPS),
                       -5.0, 5.0)
    return np.round(residual, 8), fitted


# ─────────────────────────────────────────────────────────
#  STEP 9: AUGMENTATION
# ─────────────────────────────────────────────────────────

def _aug_once(
    x: np.ndarray, y: np.ndarray, rng: np.random.Generator,
    snr: float, lag_end_frac: float, plateau_beg_frac: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate one physically-realistic synthetic curve variant.

    Four operations, all information-preserving:

    1. Amplitude scaling ±7%  — models batch-to-batch ThT dye variability.
    2. AR(1) correlated noise — mimics real instrument drift; scale ∝ 1/SNR.
       φ ~ Uniform(0.5, 0.85); AR noise is more realistic than white noise.
    3. Baseline drift + photobleach — exponential decay (instrument warm-up)
       plus linear signal decay (ThT photobleaching).
    4. Time-axis warp ±4% — mild sinusoidal warp for time-point variability.

    Phase-boundary constraints keep augmented lag below growth start
    and plateau near its original mean.

    Ref: Hamilton (1994), Time Series Analysis — AR(1) noise model
    """
    n     = len(y)
    scale = float(y.max()) + EPS
    snr_s = max(_safe_float(snr, 5.0), 1.0)

    amp_scale = rng.uniform(0.93, 1.07)
    y_scaled  = y * amp_scale

    het_sigma = (0.015 / snr_s) * (0.5 + 0.5 * y_scaled / (scale * amp_scale + EPS))
    white = rng.normal(0.0, 1.0, n)
    phi   = rng.uniform(0.5, 0.85)
    ar    = np.zeros(n)
    ar[0] = white[0]
    for i in range(1, n):
        ar[i] = phi * ar[i - 1] + np.sqrt(max(1.0 - phi ** 2, EPS)) * white[i]
    ar *= het_sigma

    drift_amp = rng.uniform(0.0, 0.008) * scale
    drift_tau = rng.uniform(0.3, 1.0) * (x[-1] - x[0] + EPS)
    baseline  = drift_amp * np.exp(-x / drift_tau)
    bleach    = scale * rng.uniform(0.0, 0.003) * np.linspace(0.0, 1.0, n)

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

    lag_idx  = max(0, min(int(lag_end_frac * n), n - 1))
    plat_idx = max(0, min(int(plateau_beg_frac * n), n - 1))
    if lag_idx > 1:
        yn[:lag_idx] = np.clip(yn[:lag_idx], 0.0, float(y[lag_idx]) * amp_scale * 1.5 + EPS)
    if plat_idx < n - 1:
        pm = float(y[plat_idx:].mean()) * amp_scale + EPS
        yn[plat_idx:] = np.clip(yn[plat_idx:], pm * 0.5, pm * 1.5)

    return x_w, yn


def _shape_score(y: np.ndarray) -> float:
    """
    Score an augmented curve on 4 sigmoid properties [0, 1].
    Curves below 0.60 are redrawn (up to 3 attempts).
    """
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
    """
    Generate n_aug synthetic variants.
    Each gets up to 3 redraws to achieve shape score ≥ 0.60.
    """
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
    xi: np.ndarray, yi: np.ndarray,
    phases: np.ndarray, phase_probs: np.ndarray,
    weights: np.ndarray,
    dm_dt: np.ndarray, d2m_dt2: np.ndarray,
    ode_residual: np.ndarray, fitted_params: dict,
    agg_estimate: np.ndarray,
    m0_uM: float, temperature_C: float, ph: float,
    is_augmented: bool,
    g_median: float = 0.0, g_iqr: float = 1.0,
) -> pd.DataFrame:
    """Assemble the 21-column PhysicsReady DataFrame for PINN training."""
    n       = len(xi)
    x_range = float(xi.max() - xi.min())
    t_norm  = (xi - xi.min()) / (x_range + EPS)

    def _fill(v) -> np.ndarray:
        f = _safe_float(v, float("nan"))
        return np.full(n, round(f, 4) if np.isfinite(f) else float("nan"))

    return pd.DataFrame({
        "t_norm":       np.round(t_norm, 6),
        "t_real":       np.round(xi, 4),
        "m_real":       np.round(np.clip(yi, 0.0, None), 4),
        "agg_estimate": np.round(np.clip(agg_estimate, 0.0, None), 4),
        "dm_dt":        np.round(dm_dt, 6),
        "d2m_dt2":      np.round(d2m_dt2, 8),
        "phase":        phases,
        "p_lag":        np.round(phase_probs[:, 0], 4),
        "p_growth":     np.round(phase_probs[:, 1], 4),
        "p_plateau":    np.round(phase_probs[:, 2], 4),
        "weight":       np.round(weights, 8),
        "ode_residual": np.round(ode_residual, 8),
        "m0_uM":        _fill(m0_uM),
        "temperature_C": _fill(temperature_C),
        "ph":           _fill(ph),
        "m_global":     np.round(global_normalize(yi, g_median, g_iqr), 6),
        "is_augmented": np.full(n, int(is_augmented), dtype=int),
        "init_kn":      _fill(fitted_params.get("kn",          float("nan"))),
        "init_kp":      _fill(fitted_params.get("kp",          float("nan"))),
        "init_k2":      _fill(fitted_params.get("k2",          float("nan"))),
        "ode_fit_mse":  _fill(fitted_params.get("ode_fit_mse", float("nan"))),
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
    """
    Stable string key for experimental conditions (rounded to 3 significant figures).
    Groups replicate curves from the same experiment to prevent data leakage in splits.
    """
    parts = [
        f"m0={_round_sf(m0, 3) if np.isfinite(m0) else 'NA'}",
        f"T={_round_sf(temp, 3) if np.isfinite(temp) else 'NA'}",
        f"ph={_round_sf(ph, 3) if np.isfinite(ph) else 'NA'}",
        f"seeds={int(has_seeds)}",
    ]
    return "|".join(parts)


def assign_splits(df: pd.DataFrame) -> pd.DataFrame:
    """
    Condition-stratified train/val/test split.

    Augmented curves are always assigned to the same split as their source.
    This prevents the most common form of data leakage in kinetics datasets:
    near-identical curves from the same experiment appearing in both train and test.

    Ref: Kapoor & Narayanan (2023), Science — leakage in ML for science
    """
    df = df.copy()
    df["split"] = "train"
    rng = np.random.default_rng(GLOBAL_SEED)

    for (cls, cond), grp in df.groupby(["class_label", "condition_hash"]):
        orig = np.array(grp.loc[grp["is_augmented"] == 0, "source_stem"].unique(), dtype=object)
        rng.shuffle(orig)
        n      = len(orig)
        n_val  = max(1, round(n * SPLIT_RATIOS["val"]))  if n >= 3 else 0
        n_test = max(1, round(n * SPLIT_RATIOS["test"])) if n >= 3 else 0
        val_s  = set(orig[:n_val])
        test_s = set(orig[n_val: n_val + n_test])

        base = (df["class_label"] == cls) & (df["condition_hash"] == cond)
        df.loc[base & df["source_stem"].isin(val_s),  "split"] = "val"
        df.loc[base & df["source_stem"].isin(test_s), "split"] = "test"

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

def compute_aug_counts(groups: dict[str, list[Path]]) -> dict[Path, int]:
    """
    Compute per-file augmentation counts to balance wild-type vs mutant.
    Minority class is augmented up to match majority. Capped at MAX_AUG.
    """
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
        log.warning("Cannot fully balance (MAX_AUG cap). Augmenting minority to cap.")
        for f in minority:
            aug[f] = MAX_AUG
        return aug

    need   = target - sum(1 + aug[f] for f in minority)
    cyc    = cycle(minority)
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
    csv_path: Path, n_aug: int, class_label: str,
    metadata_rows: list[dict],
    g_ystats: list[np.ndarray],
    g_median: float = 0.0, g_iqr: float = 1.0,
) -> None:
    """Process one source CSV through the complete pipeline."""
    try:
        raw = pd.read_csv(csv_path)
        if "value" not in raw.columns or "yvalue" not in raw.columns:
            log.warning("[SKIP] missing columns: %s", csv_path)
            return
        row_data = raw.iloc[0]
        x, y, unit_orig = parse_xy(row_data)
        if len(x) < 6 or len(x) != len(y):
            log.warning("[SKIP] bad xy: %s", csv_path)
            return
        y = np.clip(y, 0.0, None)
    except Exception as exc:
        log.warning("[SKIP] read error %s: %s", csv_path, exc)
        return

    stem = csv_path.stem
    src  = raw.iloc[0].to_dict()

    m0_uM         = parse_concentration_to_uM(str(src.get("protein_concentration", "")))
    has_seeds, _  = parse_seed_info(str(src.get("additives", "")))
    temperature_C = _safe_float(src.get("temperature"), float("nan"))
    ph            = _safe_float(src.get("ph"),          float("nan"))
    m0_val        = _safe_float(m0_uM,                  float("nan"))
    cond_hash     = make_condition_hash(m0_val, temperature_C, ph, has_seeds)

    # Phase detection on raw signal (for augmentation fracs)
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

        interp   = interpolate_xy(ax, ay)
        norm_df  = normalize_xy(interp)
        xi = interp["x"].values.astype(float)
        yi = norm_df["y"].values.astype(float)

        phases, phase_probs, _, _ = detect_phases(xi, yi)
        dm_dt, d2m_dt2 = compute_derivatives(xi, yi, phase_probs)

        snr     = compute_snr(yi)
        is_flat = np.isfinite(snr) and snr < SNR_FLOOR
        qs      = 0.5 if is_flat else float(np.clip(
            1.0 / (1.0 + np.exp(-(snr - (SNR_FLOOR + 5.0)) / 3.0)), 0.0, 1.0
        ))

        agg_est = mass_conservation(yi, m0_uM)

        if is_flat:
            ode_res, fitted_params = np.zeros_like(dm_dt), {}
        else:
            ode_res, fitted_params = ode_residual_hint(xi, yi, dm_dt, m0_uM)

        w = kinetic_weights(phase_probs, quality_score=qs, is_augmented=is_augmented)

        pr_df = build_physics_ready(
            xi, yi, phases, phase_probs, w,
            dm_dt, d2m_dt2, ode_res, fitted_params, agg_est,
            m0_val, temperature_C, ph, is_augmented, g_median, g_iqr,
        )
        save_csv(pr_df, subdir / "PhysicsReady" / f"{s}.csv")

        if not is_augmented:
            g_ystats.append(yi)

        metadata_rows.append({
            "source_stem":     stem,
            "aug_stem":        s,
            "aug_index":       aug_index,
            "is_augmented":    int(is_augmented),
            "class_label":     class_label,
            "condition_hash":  cond_hash,
            "is_flat":         int(is_flat),
            "snr":             _r(snr),
            "quality_score":   _r(qs),
            "m0_uM":           _r(m0_val),
            "temperature_C":   _r(temperature_C),
            "ph":              _r(ph),
            "has_seeds":       int(has_seeds),
            "n_points":        len(xi),
            "t_min":           _r(float(xi.min())),
            "t_max":           _r(float(xi.max())),
            "peak_y":          _r(float(yi.max())),
            "auc":             _r(float(trapezoid(yi, xi)), 2),
            "physics_ready_path": str(subdir / "PhysicsReady" / f"{s}.csv"),
            "source_time_unit": unit_orig,
            "init_kn":         _r(fitted_params.get("kn",          float("nan")), 8),
            "init_kp":         _r(fitted_params.get("kp",          float("nan")), 8),
            "init_k2":         _r(fitted_params.get("k2",          float("nan")), 8),
            "ode_fit_mse":     _r(fitted_params.get("ode_fit_mse", float("nan")), 8),
            "ode_gated":       int(fitted_params.get("ode_gated",  True)),
        })

    log.info("[OK +%2d]  %s  SNR=%.1f  %s",
             n_aug, rel, source_snr or 0.0, unit_orig)


# ─────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────

def collect_protein_groups(protein_dir: Path) -> dict[str, list[Path]]:
    groups: dict[str, list[Path]] = {"wild_type": [], "mutated": []}
    for sub in sorted(protein_dir.iterdir()):
        if not sub.is_dir() or sub.resolve() == OUTPUT_ROOT.resolve():
            continue
        key = "wild_type" if sub.name.lower() == "wild_type" else "mutated"
        groups[key].extend(sorted(sub.rglob("*.csv")))
    return groups


def write_manifest(counters: dict, protein_stats: dict) -> None:
    manifest = {
        "pipeline_version": "v19-clean",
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
                 len(groups["wild_type"]), wt_out,
                 len(groups["mutated"]),  mut_out)

        metadata_rows: list[dict]       = []
        g_ystats:      list[np.ndarray] = []

        all_files = [(f, aug_map[f], "wild_type") for f in groups["wild_type"]] + \
                    [(f, aug_map[f], "mutated")    for f in groups["mutated"]]

        # Pass 1: process all files (m_global placeholder = 0, 1)
        for csv_path, n_aug, cls in all_files:
            process_file(csv_path, n_aug, cls, metadata_rows, g_ystats)

        # Compute global normalization stats from originals
        if g_ystats:
            all_y    = np.concatenate(g_ystats)
            g_median = float(np.median(all_y))
            g_iqr    = float(np.subtract(*np.percentile(all_y, [75, 25])))
            g_iqr    = max(g_iqr, EPS)
            log.info("  Global y: median=%.4f  IQR=%.4f", g_median, g_iqr)
        else:
            g_median, g_iqr = 0.0, 1.0

        # Pass 2: update m_global in all PhysicsReady files
        for row in metadata_rows:
            p = Path(row["physics_ready_path"])
            if p.exists():
                df = pd.read_csv(p)
                df["m_global"] = np.round(
                    global_normalize(df["m_real"].values, g_median, g_iqr), 6
                )
                save_csv(df, p)
            row.update({"y_global_median": round(g_median, 4),
                        "y_global_iqr":    round(g_iqr, 4)})

        protein_stats[protein_dir.name] = {"y_global_median": g_median, "y_global_iqr": g_iqr}

        # Assign splits and write metadata
        meta_df = assign_splits(pd.DataFrame(metadata_rows))
        save_csv(meta_df, OUTPUT_ROOT / protein_dir.name / "metadata.csv")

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

    write_manifest(counters, protein_stats)
    log.info(
        "\n=== Pipeline v19-clean complete ===\n"
        "  Output            : %s/\n"
        "  PhysicsReady files: %d\n"
        "  Flat (flagged)    : %d\n"
        "  Metadata rows     : %d",
        OUTPUT_ROOT, counters["physics_ready"],
        counters["flat_flagged"], counters["metadata_rows"],
    )


if __name__ == "__main__":
    import hashlib   # ensure available in module scope
    main()

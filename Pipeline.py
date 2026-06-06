from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from scipy.interpolate import PchipInterpolator
from scipy.signal import savgol_filter
from typing import Dict, List, Optional, Tuple
import copy
import csv
import logging
import numpy as np
import pandas as pd
import re
import sys
import time as _time

GLOBAL_SEED: int = 20240517

TIME_UNIT_TO_MINUTES: Dict[str, float] = {
    "seconds": 1.0 / 60.0,
    "second": 1.0 / 60.0,
    "sec": 1.0 / 60.0,
    "s": 1.0 / 60.0,
    "minutes": 1.0,
    "minute": 1.0,
    "min": 1.0,
    "m": 1.0,
    "hours": 60.0,
    "hour": 60.0,
    "hr": 60.0,
    "hrs": 60.0,
    "h": 60.0,
    "days": 60.0 * 24.0,
    "day": 60.0 * 24.0,
    "d": 60.0 * 24.0,
}

@dataclass(frozen=True)
# Thresholds for accepting a raw curve as valid.
class ValidationConfig:
    min_points: int = 6
    min_signal_range: float = 1e-9
    neg_signal_tolerance: float = 1e-6

@dataclass(frozen=True)
# Noise levels and attempt budget for replicate generation.
class NoiseConfig:
    gaussian_rel_sigma: float = 0.012
    hetero_rel_sigma: float = 0.018
    ar1_phi: float = 0.45
    ar1_rel_sigma: float = 0.010
    max_attempts_per_replicate: int = 40

@dataclass(frozen=True)
# How many replicates to make per ABeta40 file.
class AugmentationPolicy:
    abeta40_replicates_per_file: int = 3

REPLICATE_TOLERANCES: Dict[str, float] = {
    "lag_time": 0.03,
    "max_slope": 0.05,
    "inflection": 0.03,
    "t10": 0.03,
    "t50": 0.03,
    "t90": 0.03,
    "plateau": 0.03,
}

@dataclass(frozen=True)
# Fixed number of points every curve is resampled to.
class InterpolationConfig:
    n_points: int = 120

@dataclass(frozen=True)
# Quantiles and fractions used for scaling and SNR.
class NormalizationConfig:
    baseline_quantile: float = 0.05
    plateau_quantile: float = 0.95
    baseline_fraction: float = 0.15
    plateau_fraction: float = 0.15
    min_amplitude: float = 1e-9
    snr_noise_floor_frac: float = 1e-3
    snr_cap: float = 1.0e4

@dataclass(frozen=True)
# Hidden Markov Model settings for phase detection.
class HMMConfig:
    n_states: int = 3
    n_features: int = 3
    n_restarts: int = 8
    max_iter: int = 120
    tol: float = 1e-4
    covariance_regularization: float = 1e-3
    min_variance: float = 1e-6
    transition_pseudocount: float = 1e-3
    # Minimum fraction of points each phase must occupy so every curve
    # shows all three phases (Lag, Growth, Plateau) clearly.
    min_phase_fraction: float = 0.05

@dataclass(frozen=True)
# Local-polynomial derivative window settings.
class DerivativeConfig:
    polyorder: int = 2
    base_half_window: int = 5
    min_half_window: int = 2

@dataclass(frozen=True)
# Inverse-frequency phase-weighting options.
class WeightingConfig:
    smoothing: float = 1.0
    normalize_to_mean_one: bool = True

MUTATION_FOLDER: Dict[str, str] = {
    "Wild_Type": "Wild_Type",
    "Single": "Single_Mutation",
    "Double": "Double_Mutation",
}

# Metadata is written to the shared top-level folder only, not per-group.
GROUP_STAGE_DIRS: Tuple[str, ...] = (
    "Augmentation",
    "Interpolation",
    "Normalization",
    "Weighting",
    "PINNs_Ready",
)

@dataclass(frozen=True)
# Folder names and per-group directory rules.
class OutputLayout:
    root_name: str = "Processed_Data"
    augmentation: str = "Augmentation"
    interpolation: str = "Interpolation"
    normalization: str = "Normalization"
    weighting: str = "Weighting"
    pinns_ready: str = "PINNs_Ready"
    metadata: str = "Metadata"

    @staticmethod
    def group_relpath(protein_type: str, mutation_type: str) -> str:
        return f"{protein_type}/{MUTATION_FOLDER.get(mutation_type, mutation_type)}"

    @staticmethod
    def group_has_augmentation(protein_type: str, mutation_type: str) -> bool:
        return not (protein_type == "ABeta42" and mutation_type == "Wild_Type")

    def group_subdirs(self, protein_type: str, mutation_type: str) -> Tuple[str, ...]:
        base = self.group_relpath(protein_type, mutation_type)
        dirs = []
        for stage in GROUP_STAGE_DIRS:
            if stage == "Augmentation" and not self.group_has_augmentation(
                    protein_type, mutation_type):
                continue
            dirs.append(f"{base}/{stage}")
        return tuple(dirs)

    def shared_subdirs(self) -> Tuple[str, ...]:
        return (self.metadata,)

@dataclass(frozen=True)
# Top-level container holding every stage config.
class PipelineConfig:
    input_root: Path
    output_root: Path
    seed: int = GLOBAL_SEED
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    noise: NoiseConfig = field(default_factory=NoiseConfig)
    policy: AugmentationPolicy = field(default_factory=AugmentationPolicy)
    interpolation: InterpolationConfig = field(default_factory=InterpolationConfig)
    normalization: NormalizationConfig = field(default_factory=NormalizationConfig)
    hmm: HMMConfig = field(default_factory=HMMConfig)
    derivative: DerivativeConfig = field(default_factory=DerivativeConfig)
    weighting: WeightingConfig = field(default_factory=WeightingConfig)
    layout: OutputLayout = field(default_factory=OutputLayout)

_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)-22s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
_CONFIGURED = False

# Set up console and optional file logging.
def configure_logging(log_file: Optional[Path] = None,
                      level: int = logging.INFO) -> None:
    global _CONFIGURED
    root = logging.getLogger("amyloid")
    root.setLevel(level)
    root.handlers.clear()
    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)
    stream = logging.StreamHandler(stream=sys.stdout)
    stream.setFormatter(formatter)
    root.addHandler(stream)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
        fh.setFormatter(formatter)
        root.addHandler(fh)
    root.propagate = False
    _CONFIGURED = True

# Return a namespaced logger, configuring once if needed.
def get_logger(name: str) -> logging.Logger:
    if not _CONFIGURED:
        configure_logging()
    return logging.getLogger(f"amyloid.{name}")

@dataclass
# Per-sample experimental metadata.
class CurveMetadata:
    entry_id: str
    source_file: str
    protein_type: str
    mutation_type: str
    concentration: Optional[float]
    concentration_raw: str
    temperature: Optional[float]
    ph: Optional[float]
    seeding: str
    is_seeded: bool
    time_unit_original: str
    snr: Optional[float] = None
    replicate_flag: bool = False
    replicate_number: int = 0

@dataclass
# One aggregation curve and all its processed arrays.
class Curve:
    metadata: CurveMetadata
    sample_id: str
    raw_time: np.ndarray = field(default_factory=lambda: np.empty(0))
    raw_signal: np.ndarray = field(default_factory=lambda: np.empty(0))
    interp_time: Optional[np.ndarray] = None
    interp_signal: Optional[np.ndarray] = None
    norm_time: Optional[np.ndarray] = None
    norm_signal: Optional[np.ndarray] = None
    d1: Optional[np.ndarray] = None
    d2: Optional[np.ndarray] = None
    phase_labels: Optional[np.ndarray] = None
    phase_weight: Optional[np.ndarray] = None

    @property
    def n_raw(self) -> int:
        return int(self.raw_time.shape[0])

@dataclass
# Record of one replicate acceptance/rejection.
class ReplicateAudit:
    original_file: str
    replicate_file: str
    lag_shift: float
    growth_rate_shift: float
    max_slope_shift: float
    inflection_shift: float
    t10_shift: float
    t50_shift: float
    t90_shift: float
    plateau_shift: float
    accepted: bool
    reason: str

_PROTEIN_DIR_MAP: Dict[str, str] = {
    "abeta40": "ABeta40",
    "abeta42": "ABeta42",
}

_MUTATION_DIR_MAP: Dict[str, str] = {
    "wild_type": "Wild_Type",
    "wildtype": "Wild_Type",
    "wt": "Wild_Type",
    "single_mutation": "Single",
    "single": "Single",
    "double_mutation": "Double",
    "double": "Double",
}

def _classify_from_path(
        csv_path: Path,
        input_root: Path) -> Optional[Tuple[str, str]]:
    rel_parts = csv_path.relative_to(input_root).parts
    if len(rel_parts) < 3:
        return None
    protein_key = rel_parts[0].strip().lower()
    mutation_key = rel_parts[1].strip().lower()
    protein = _PROTEIN_DIR_MAP.get(protein_key)
    mutation = _MUTATION_DIR_MAP.get(mutation_key)
    if protein is None or mutation is None:
        return None
    return protein, mutation

def _parse_float_array(raw: str) -> np.ndarray:
    if raw is None:
        return np.empty(0)
    tokens = [tok.strip() for tok in str(raw).split(",")]
    vals: List[float] = []
    for tok in tokens:
        if tok == "":
            continue
        vals.append(float(tok))
    return np.asarray(vals, dtype=float)

_CONC_RE = re.compile(r"([-+]?\d*\.?\d+)")

def _parse_concentration(raw: str) -> Tuple[Optional[float], str]:
    if raw is None:
        return None, ""
    s = str(raw).strip()
    if s == "":
        return None, s
    m = _CONC_RE.search(s)
    if not m:
        return None, s
    value = float(m.group(1))
    low = s.lower()
    if "nm" in low:
        value *= 1e-3
    elif "mm" in low:
        value *= 1e3
    return value, s

def _parse_optional_float(raw: str) -> Optional[float]:
    if raw is None:
        return None
    s = str(raw).strip()
    if s == "":
        return None
    try:
        return float(s)
    except ValueError:
        m = _CONC_RE.search(s)
        return float(m.group(1)) if m else None

_SEED_RE = re.compile(r"seed", re.IGNORECASE)

def _parse_seeding(additives: str, remarks: str) -> Tuple[str, bool]:
    for source in (additives, remarks):
        if source and _SEED_RE.search(source):
            clauses = [c.strip() for c in str(source).split(",")]
            seed_clauses = [c for c in clauses if _SEED_RE.search(c)]
            desc = "; ".join(seed_clauses) if seed_clauses else str(source).strip()
            return desc, True
    return "Unseeded", False

def _time_factor(unit_key: str) -> float:
    if unit_key not in TIME_UNIT_TO_MINUTES:
        raise KeyError(f"Unknown time unit '{unit_key}'")
    return TIME_UNIT_TO_MINUTES[unit_key]

def _convert_time(
        time_vals: np.ndarray,
        unit_raw: str) -> Tuple[np.ndarray, str]:
    unit_key = (unit_raw or "").strip().lower()
    return time_vals * _time_factor(unit_key), unit_key

def _clean_curve(
        time: np.ndarray,
        signal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    order = np.argsort(time, kind="mergesort")
    time = time[order]
    signal = signal[order]
    unique_times: List[float] = []
    unique_signals: List[float] = []
    i = 0
    n = time.shape[0]
    while i < n:
        j = i
        while j + 1 < n and time[j + 1] <= time[i]:
            j += 1
        unique_times.append(float(time[i]))
        unique_signals.append(float(np.mean(signal[i:j + 1])))
        i = j + 1
    return np.asarray(unique_times), np.asarray(unique_signals)

# Raised when a raw curve fails validation.
class ValidationError(Exception):
    pass

def _validate(
        time: np.ndarray,
        signal: np.ndarray,
        config: PipelineConfig) -> Tuple[np.ndarray, np.ndarray]:
    v = config.validation
    if time.size == 0 or signal.size == 0:
        raise ValidationError("empty curve")
    if time.size != signal.size:
        raise ValidationError(
            f"length mismatch: time={time.size} signal={signal.size}")
    if not np.all(np.isfinite(time)) or not np.all(np.isfinite(signal)):
        raise ValidationError("non-finite values present")
    if np.any(signal < -v.neg_signal_tolerance):
        raise ValidationError("negative signal beyond tolerance")
    signal = np.clip(signal, 0.0, None)
    time, signal = _clean_curve(time, signal)
    if time.size < v.min_points:
        raise ValidationError(
            f"insufficient points: {time.size} < {v.min_points}")
    if (signal.max() - signal.min()) < v.min_signal_range:
        raise ValidationError("degenerate flat curve")
    if np.any(np.diff(time) <= 0):
        raise ValidationError("time axis not strictly increasing after cleaning")
    return time, signal

# Read raw CSVs, validate, and build Curve objects.
def parse_dataset(
        config: PipelineConfig) -> Tuple[List[Curve], List[Dict[str, str]]]:
    log = get_logger("parsing")
    input_root = config.input_root
    csv_paths = sorted(input_root.rglob("*.csv"))
    log.info("Discovered %d CSV files under %s", len(csv_paths), input_root)

    curves: List[Curve] = []
    rejections: List[Dict[str, str]] = []

    for path in csv_paths:
        rel = str(path.relative_to(input_root))
        classification = _classify_from_path(path, input_root)
        if classification is None:
            rejections.append({"file": rel, "reason": "unrecognised folder hierarchy"})
            log.warning("REJECT %s : folder hierarchy not recognised", rel)
            continue
        protein_type, mutation_type = classification

        try:
            with open(path, newline="", encoding="utf-8", errors="replace") as fh:
                rows = list(csv.DictReader(fh))
        except Exception as exc:
            rejections.append({"file": rel, "reason": f"read error: {exc}"})
            log.warning("REJECT %s : read error %s", rel, exc)
            continue

        if not rows:
            rejections.append({"file": rel, "reason": "no data rows"})
            log.warning("REJECT %s : no data rows", rel)
            continue

        row = rows[0]
        try:
            time_raw = _parse_float_array(row.get("value", ""))
            signal_raw = _parse_float_array(row.get("yvalue", ""))
            unit_raw = row.get("unit", "")
            time_min, unit_key = _convert_time(time_raw, unit_raw)
            time_min, signal_clean = _validate(time_min, signal_raw, config)
        except (ValidationError, KeyError, ValueError) as exc:
            rejections.append({"file": rel, "reason": str(exc)})
            log.warning("REJECT %s : %s", rel, exc)
            continue

        conc_val, conc_raw = _parse_concentration(row.get("protein_concentration", ""))
        seeding_desc, is_seeded = _parse_seeding(
            row.get("additives", ""), row.get("remarks", ""))

        meta = CurveMetadata(
            entry_id=str(row.get("entry", path.stem)).strip(),
            source_file=rel,
            protein_type=protein_type,
            mutation_type=mutation_type,
            concentration=conc_val,
            concentration_raw=conc_raw,
            temperature=_parse_optional_float(row.get("temperature", "")),
            ph=_parse_optional_float(row.get("ph", "")),
            seeding=seeding_desc,
            is_seeded=is_seeded,
            time_unit_original=unit_key,
            replicate_flag=False,
            replicate_number=0,
        )
        curves.append(Curve(
            metadata=meta,
            sample_id=meta.entry_id,
            raw_time=time_min,
            raw_signal=signal_clean,
        ))

    log.info("Parsing complete: %d accepted, %d rejected",
             len(curves), len(rejections))
    _log_class_counts(curves, log)
    return curves, rejections

def _log_class_counts(curves: List[Curve], log: logging.Logger) -> None:
    counts: Dict[Tuple[str, str], int] = {}
    for c in curves:
        key = (c.metadata.protein_type, c.metadata.mutation_type)
        counts[key] = counts.get(key, 0) + 1
    for (prot, mut), n in sorted(counts.items()):
        log.info("  %-8s %-10s : %d files", prot, mut, n)

_T_FRACTIONS: Dict[str, float] = {
    "t10": 0.10,
    "t25": 0.25,
    "t50": 0.50,
    "t75": 0.75,
    "t90": 0.90,
}

def _robust_baseline_plateau(
        signal: np.ndarray,
        baseline_q: float = 0.05,
        plateau_q: float = 0.95) -> Tuple[float, float]:
    baseline = float(np.quantile(signal, baseline_q))
    plateau = float(np.quantile(signal, plateau_q))
    if plateau <= baseline:
        plateau = float(signal.max())
        baseline = float(signal.min())
    return baseline, plateau

def _smooth_for_geometry(signal: np.ndarray) -> np.ndarray:
    n = signal.shape[0]
    if n < 5:
        return signal.copy()
    win = min(n if n % 2 == 1 else n - 1, 11)
    if win < 5:
        win = 5 if n >= 5 else (n if n % 2 == 1 else n - 1)
    win = min(win, n if n % 2 == 1 else n - 1)
    if win < 3:
        return signal.copy()
    poly = min(3, win - 1)
    return savgol_filter(signal, window_length=win, polyorder=poly)

def _crossing_time(
        time: np.ndarray,
        frac_curve: np.ndarray,
        level: float) -> float:
    idx = np.where(frac_curve >= level)[0]
    if idx.size == 0:
        return float(time[-1])
    k = int(idx[0])
    if k == 0:
        return float(time[0])
    y0, y1 = frac_curve[k - 1], frac_curve[k]
    t0, t1 = time[k - 1], time[k]
    if y1 == y0:
        return float(t1)
    w = (level - y0) / (y1 - y0)
    return float(t0 + w * (t1 - t0))

def _interval_slope(
        time: np.ndarray,
        frac: np.ndarray,
        t_start: float,
        t_end: float) -> float:
    if t_end <= t_start:
        return 0.0
    f_start = float(np.interp(t_start, time, frac))
    f_end = float(np.interp(t_end, time, frac))
    return float((f_end - f_start) / (t_end - t_start))

# Extract lag, slope, inflection, t-values, plateau, AUC.
def compute_kinetic_features(
        time: np.ndarray,
        signal: np.ndarray,
        baseline_q: float = 0.05,
        plateau_q: float = 0.95) -> Dict[str, float]:
    time = np.asarray(time, dtype=float)
    signal = np.asarray(signal, dtype=float)

    baseline, plateau = _robust_baseline_plateau(signal, baseline_q, plateau_q)
    amplitude = max(plateau - baseline, 1e-12)
    smooth = _smooth_for_geometry(signal)
    frac = np.clip((smooth - baseline) / amplitude, 0.0, 1.0)

    dt = np.gradient(time)
    dt[dt == 0] = np.finfo(float).eps
    slope = np.gradient(smooth) / dt

    max_slope_idx = int(np.argmax(slope))
    max_slope = float(slope[max_slope_idx])
    inflection_time = float(time[max_slope_idx])
    inflection_signal = float(smooth[max_slope_idx])
    growth_rate = float(max_slope / amplitude)

    if abs(max_slope) < 1e-12:
        lag_time = float(time[0])
    else:
        lag_time = inflection_time - (inflection_signal - baseline) / max_slope
        lag_time = float(np.clip(lag_time, time[0], time[-1]))

    t_values = {name: _crossing_time(time, frac, lvl)
                for name, lvl in _T_FRACTIONS.items()}

    auc = float(np.trapezoid(frac, time))

    return {
        "lag_time": lag_time,
        "growth_rate": growth_rate,
        "max_slope": max_slope,
        "inflection": inflection_time,
        "plateau": plateau,
        "auc": auc,
        "early_growth_slope": _interval_slope(
            time, frac, t_values["t10"], t_values["t50"]),
        "mid_growth_slope": _interval_slope(
            time, frac, t_values["t25"], t_values["t75"]),
        **t_values,
    }

# Relative change between an original and replicate feature.
def relative_shift(
        original: float,
        replicate: float,
        reference_scale: Optional[float] = None) -> float:
    if reference_scale is not None and reference_scale > 0:
        return abs(replicate - original) / reference_scale
    denom = abs(original)
    if denom < 1e-12:
        return 0.0 if abs(replicate) < 1e-12 else 1.0
    return abs(replicate - original) / denom

_GATE_KEYS: Dict[str, Tuple[str, bool]] = {
    "lag_time": ("lag_time", True),
    "max_slope": ("max_slope", False),
    "inflection": ("inflection", True),
    "t10": ("t10", True),
    "t50": ("t50", True),
    "t90": ("t90", True),
    "plateau": ("plateau", False),
}

def _amplitude(signal: np.ndarray) -> float:
    lo = np.quantile(signal, 0.05)
    hi = np.quantile(signal, 0.95)
    amp = float(hi - lo)
    if amp <= 0:
        amp = float(signal.max() - signal.min())
    return max(amp, 1e-9)

def _gaussian_noise(
        n: int,
        amp: float,
        cfg: NoiseConfig,
        rng: np.random.Generator) -> np.ndarray:
    return rng.normal(0.0, cfg.gaussian_rel_sigma * amp, size=n)

def _heteroscedastic_noise(
        signal: np.ndarray,
        amp: float,
        cfg: NoiseConfig,
        rng: np.random.Generator) -> np.ndarray:
    lo = float(np.min(signal))
    frac = (signal - lo) / amp
    frac = np.clip(frac, 0.0, None)
    local_sigma = cfg.hetero_rel_sigma * amp * frac
    return rng.normal(0.0, 1.0, size=signal.shape[0]) * local_sigma

def _ar1_noise(
        n: int,
        amp: float,
        cfg: NoiseConfig,
        rng: np.random.Generator) -> np.ndarray:
    phi = cfg.ar1_phi
    innov_sigma = cfg.ar1_rel_sigma * amp
    e = np.zeros(n)
    init_std = innov_sigma / np.sqrt(max(1.0 - phi * phi, 1e-6))
    e[0] = rng.normal(0.0, init_std)
    innovations = rng.normal(0.0, innov_sigma, size=n)
    for t in range(1, n):
        e[t] = phi * e[t - 1] + innovations[t]
    return e - float(np.mean(e))

def _generate_candidate(
        signal: np.ndarray,
        config: PipelineConfig,
        rng: np.random.Generator) -> np.ndarray:
    cfg = config.noise
    amp = _amplitude(signal)
    noisy = (
        signal
        + _gaussian_noise(signal.shape[0], amp, cfg, rng)
        + _heteroscedastic_noise(signal, amp, cfg, rng)
        + _ar1_noise(signal.shape[0], amp, cfg, rng)
    )
    return np.clip(noisy, 0.0, None)

def _evaluate_replicate(
        time: np.ndarray,
        original_signal: np.ndarray,
        candidate_signal: np.ndarray,
        orig_feats: Dict[str, float]
) -> Tuple[bool, str, Dict[str, float]]:
    cand_feats = compute_kinetic_features(time, candidate_signal)
    span = float(time[-1] - time[0]) if time.size > 1 else 1.0
    shifts: Dict[str, float] = {}
    failed: List[str] = []
    for key, (feat_name, time_like) in _GATE_KEYS.items():
        ref_scale = span if time_like else None
        shift = relative_shift(orig_feats[feat_name], cand_feats[feat_name], ref_scale)
        shifts[key] = shift
        if shift > REPLICATE_TOLERANCES[key]:
            failed.append(
                f"{key}={shift * 100:.2f}%>{REPLICATE_TOLERANCES[key] * 100:.0f}%")
    shifts["growth_rate"] = relative_shift(
        orig_feats["growth_rate"], cand_feats["growth_rate"], None)
    accepted = len(failed) == 0
    reason = "accepted" if accepted else "rejected: " + ", ".join(failed)
    return accepted, reason, shifts

def _make_replicate_curve(
        original: Curve,
        candidate_signal: np.ndarray,
        replicate_number: int) -> Curve:
    meta = copy.deepcopy(original.metadata)
    meta.replicate_flag = True
    meta.replicate_number = replicate_number
    meta.source_file = original.metadata.source_file
    return Curve(
        metadata=meta,
        sample_id=f"{original.metadata.entry_id}_rep{replicate_number}",
        raw_time=original.raw_time.copy(),
        raw_signal=candidate_signal,
    )

def _build_audit(
        orig_file: str,
        rep_file: str,
        shifts: Dict[str, float],
        accepted: bool,
        reason: str) -> ReplicateAudit:
    def g(k: str) -> float:
        return float(shifts.get(k, float("nan")))
    return ReplicateAudit(
        original_file=orig_file,
        replicate_file=rep_file,
        lag_shift=g("lag_time"),
        growth_rate_shift=g("growth_rate"),
        max_slope_shift=g("max_slope"),
        inflection_shift=g("inflection"),
        t10_shift=g("t10"),
        t50_shift=g("t50"),
        t90_shift=g("t90"),
        plateau_shift=g("plateau"),
        accepted=accepted,
        reason=reason,
    )

def _try_generate_one(
        original: Curve,
        replicate_number: int,
        orig_feats: Dict[str, float],
        config: PipelineConfig,
        rng: np.random.Generator) -> Tuple[Optional[Curve], ReplicateAudit]:
    time = original.raw_time
    rep_file = f"{original.metadata.entry_id}_rep{replicate_number}"
    last_shifts: Dict[str, float] = {}
    last_reason = "rejected: no attempts"
    for _ in range(config.noise.max_attempts_per_replicate):
        candidate = _generate_candidate(original.raw_signal, config, rng)
        accepted, reason, shifts = _evaluate_replicate(
            time, original.raw_signal, candidate, orig_feats)
        last_shifts, last_reason = shifts, reason
        if accepted:
            curve = _make_replicate_curve(original, candidate, replicate_number)
            audit = _build_audit(original.metadata.source_file, rep_file,
                                  shifts, True, reason)
            return curve, audit
    audit = _build_audit(original.metadata.source_file, rep_file,
                         last_shifts, False, last_reason)
    return None, audit

def _augment_abeta40(
        curves: List[Curve],
        config: PipelineConfig,
        rng: np.random.Generator,
        log: logging.Logger) -> Tuple[List[Curve], List[ReplicateAudit]]:
    target = config.policy.abeta40_replicates_per_file
    produced: List[Curve] = []
    audits: List[ReplicateAudit] = []
    for original in curves:
        orig_feats = compute_kinetic_features(original.raw_time, original.raw_signal)
        accepted_count = 0
        slot = 1
        while accepted_count < target:
            curve, audit = _try_generate_one(
                original, accepted_count + 1, orig_feats, config, rng)
            audits.append(audit)
            if curve is not None:
                produced.append(curve)
                accepted_count += 1
            slot += 1
            if slot > target * (config.noise.max_attempts_per_replicate + 2):
                log.error(
                    "ABeta40 %s: only %d/%d replicates accepted (giving up)",
                    original.metadata.entry_id, accepted_count, target)
                break
    log.info(
        "ABeta40 augmentation: %d originals -> %d accepted replicates (%d audit rows)",
        len(curves), len(produced), len(audits))
    return produced, audits

def _augment_abeta42_mutations(
        mutation_curves: List[Curve],
        n_needed: int,
        config: PipelineConfig,
        rng: np.random.Generator,
        log: logging.Logger) -> Tuple[List[Curve], List[ReplicateAudit]]:
    produced: List[Curve] = []
    audits: List[ReplicateAudit] = []
    if n_needed <= 0 or not mutation_curves:
        return produced, audits
    feats_cache = {
        c.sample_id: compute_kinetic_features(c.raw_time, c.raw_signal)
        for c in mutation_curves
    }
    per_file_counter: Dict[str, int] = {c.sample_id: 0 for c in mutation_curves}
    accepted_total = 0
    max_total_attempts = (n_needed * (config.noise.max_attempts_per_replicate + 4)
                          + len(mutation_curves) * 4)
    attempts = 0
    idx = 0
    while accepted_total < n_needed and attempts < max_total_attempts:
        source = mutation_curves[idx % len(mutation_curves)]
        idx += 1
        attempts += 1
        rep_num = per_file_counter[source.sample_id] + 1
        curve, audit = _try_generate_one(
            source, rep_num, feats_cache[source.sample_id], config, rng)
        audits.append(audit)
        if curve is not None:
            per_file_counter[source.sample_id] = rep_num
            produced.append(curve)
            accepted_total += 1
    if accepted_total < n_needed:
        log.error(
            "ABeta42 mutations: only %d/%d replicates accepted after %d attempts",
            accepted_total, n_needed, attempts)
    log.info(
        "ABeta42 mutation augmentation: target=%d, accepted=%d (%d audit rows)",
        n_needed, accepted_total, len(audits))
    return produced, audits

# Create biologically faithful synthetic replicates.
def generate_replicates(
        curves: List[Curve],
        config: PipelineConfig) -> Tuple[List[Curve], List[ReplicateAudit]]:
    log = get_logger("replicates")
    rng = np.random.default_rng(config.seed)

    ab40 = [c for c in curves if c.metadata.protein_type == "ABeta40"]
    ab42 = [c for c in curves if c.metadata.protein_type == "ABeta42"]
    ab42_wt = [c for c in ab42 if c.metadata.mutation_type == "Wild_Type"]
    ab42_mut = [c for c in ab42 if c.metadata.mutation_type in ("Single", "Double")]

    log.info(
        "Augmentation inputs: ABeta40=%d, ABeta42_WT=%d, ABeta42_mutations=%d",
        len(ab40), len(ab42_wt), len(ab42_mut))

    audits: List[ReplicateAudit] = []
    replicates: List[Curve] = []

    ab40_reps, ab40_audits = _augment_abeta40(ab40, config, rng, log)
    replicates.extend(ab40_reps)
    audits.extend(ab40_audits)

    n_needed = max(len(ab42_wt) - len(ab42_mut), 0)
    log.info(
        "ABeta42 balancing: WT=%d, mutations=%d -> need %d mutation replicates",
        len(ab42_wt), len(ab42_mut), n_needed)

    ab42_reps, ab42_audits = _augment_abeta42_mutations(
        ab42_mut, n_needed, config, rng, log)
    replicates.extend(ab42_reps)
    audits.extend(ab42_audits)

    all_curves = list(curves) + replicates

    from collections import Counter
    by_class = Counter(
        (c.metadata.protein_type, c.metadata.mutation_type) for c in all_curves)
    log.info("Post-augmentation class counts:")
    for (prot, mut), n in sorted(by_class.items()):
        log.info("  %-8s %-10s : %d", prot, mut, n)
    ab42_wt_n = sum(1 for c in all_curves
                    if c.metadata.protein_type == "ABeta42"
                    and c.metadata.mutation_type == "Wild_Type")
    ab42_mut_n = sum(1 for c in all_curves
                     if c.metadata.protein_type == "ABeta42"
                     and c.metadata.mutation_type in ("Single", "Double"))
    log.info("ABeta42 balance: WT=%d vs mutations=%d", ab42_wt_n, ab42_mut_n)
    return all_curves, audits

# PCHIP-resample one curve onto a uniform time grid.
def interpolate_curve(curve: Curve, config: PipelineConfig) -> None:
    n_points = config.interpolation.n_points
    t = curve.raw_time
    y = curve.raw_signal
    t_uniform = np.linspace(float(t[0]), float(t[-1]), n_points)
    interpolator = PchipInterpolator(t, y, extrapolate=False)
    y_uniform = interpolator(t_uniform)
    if np.isnan(y_uniform[0]):
        y_uniform[0] = y[0]
    if np.isnan(y_uniform[-1]):
        y_uniform[-1] = y[-1]
    if np.any(np.isnan(y_uniform)):
        y_uniform = np.interp(t_uniform, t, y)
    y_uniform = np.clip(y_uniform, 0.0, None)
    curve.interp_time = t_uniform
    curve.interp_signal = y_uniform

# Interpolate every curve to the fixed point count.
def interpolate_all(curves: List[Curve], config: PipelineConfig) -> None:
    log = get_logger("interpolation")
    for curve in curves:
        interpolate_curve(curve, config)
    log.info("Interpolation complete: %d curves -> %d points each",
             len(curves), config.interpolation.n_points)

def _estimate_baseline_plateau(
        signal: np.ndarray,
        config: PipelineConfig) -> Tuple[float, float]:
    nc = config.normalization
    baseline = float(np.quantile(signal, nc.baseline_quantile))
    plateau = float(np.quantile(signal, nc.plateau_quantile))
    if plateau - baseline < nc.min_amplitude:
        baseline = float(signal.min())
        plateau = float(signal.max())
    return baseline, plateau

def _compute_snr(
        signal: np.ndarray,
        baseline: float,
        plateau: float,
        config: PipelineConfig) -> float:
    nc = config.normalization
    n = signal.shape[0]
    n_base = max(int(round(nc.baseline_fraction * n)), 3)
    n_plat = max(int(round(nc.plateau_fraction * n)), 3)
    n_base = min(n_base, n)
    n_plat = min(n_plat, n)
    base_region = signal[:n_base]
    plat_region = signal[-n_plat:]
    noise_var = 0.5 * (np.var(base_region) + np.var(plat_region))
    noise_std = float(np.sqrt(max(noise_var, 1e-18)))
    amplitude = max(plateau - baseline, nc.min_amplitude)
    noise_floor = nc.snr_noise_floor_frac * amplitude
    noise_std = max(noise_std, noise_floor)
    snr = amplitude / noise_std
    return float(min(snr, nc.snr_cap))

# Min-max scale time and signal to [0,1] and compute SNR.
def normalize_curve(curve: Curve, config: PipelineConfig) -> None:
    nc = config.normalization
    t = curve.interp_time
    y = curve.interp_signal
    if t is None or y is None:
        raise RuntimeError(
            f"Curve {curve.sample_id} not interpolated before normalisation")
    t_min, t_max = float(t[0]), float(t[-1])
    span = max(t_max - t_min, np.finfo(float).eps)
    norm_time = (t - t_min) / span
    y_min = float(np.min(y))
    y_max = float(np.max(y))
    amplitude = max(y_max - y_min, nc.min_amplitude)
    norm_signal = (y - y_min) / amplitude
    norm_signal = np.clip(norm_signal, 0.0, 1.0)
    rob_baseline, rob_plateau = _estimate_baseline_plateau(y, config)
    snr = _compute_snr(y, rob_baseline, rob_plateau, config)
    curve.norm_time = norm_time
    curve.norm_signal = norm_signal
    curve.metadata.snr = snr

# Normalize every curve and log SNR summary.
def normalize_all(curves: List[Curve], config: PipelineConfig) -> None:
    log = get_logger("normalization")
    for curve in curves:
        normalize_curve(curve, config)
    snrs = np.array([c.metadata.snr for c in curves if c.metadata.snr is not None])
    log.info(
        "Normalisation complete: %d curves | SNR median=%.1f, p10=%.1f, p90=%.1f",
        len(curves),
        float(np.median(snrs)) if snrs.size else float("nan"),
        float(np.percentile(snrs, 10)) if snrs.size else float("nan"),
        float(np.percentile(snrs, 90)) if snrs.size else float("nan"),
    )

def _local_poly_derivatives(
        x: np.ndarray,
        y: np.ndarray,
        polyorder: int,
        base_half: int,
        min_half: int) -> Tuple[np.ndarray, np.ndarray]:
    n = x.shape[0]
    d1 = np.zeros(n)
    d2 = np.zeros(n)
    for i in range(n):
        half = base_half
        left = i - half
        right = i + half
        if left < 0:
            left = 0
        if right > n - 1:
            right = n - 1
        while (right - left) < max(polyorder, 2 * min_half):
            if left > 0:
                left -= 1
            elif right < n - 1:
                right += 1
            else:
                break
        xs = x[left:right + 1]
        ys = y[left:right + 1]
        x0 = x[i]
        xc = xs - x0
        order = min(polyorder, xs.shape[0] - 1)
        if order < 1:
            d1[i] = 0.0
            d2[i] = 0.0
            continue
        span = max(np.max(np.abs(xc)), 1e-12)
        w = (1.0 - np.abs(xc / span) ** 3) ** 3
        w = np.clip(w, 1e-6, None)
        coeffs = np.polyfit(xc, ys, order, w=np.sqrt(w))
        d1[i] = coeffs[-2] if order >= 1 else 0.0
        d2[i] = 2.0 * coeffs[-3] if order >= 2 else 0.0
    return d1, d2

# First and second derivatives on normalized data.
def compute_derivatives(curve: Curve, config: PipelineConfig) -> None:
    dc = config.derivative
    x = curve.norm_time
    y = curve.norm_signal
    if x is None or y is None:
        raise RuntimeError(
            f"Curve {curve.sample_id} not normalised before derivatives")
    d1, d2 = _local_poly_derivatives(
        x, y, dc.polyorder, dc.base_half_window, dc.min_half_window)
    curve.d1 = d1
    curve.d2 = d2

# Compute derivatives for every curve.
def compute_all_derivatives(curves: List[Curve], config: PipelineConfig) -> None:
    log = get_logger("derivatives")
    for curve in curves:
        compute_derivatives(curve, config)
    log.info("Derivative computation complete: %d curves", len(curves))

_LOG_ZERO = -1e300

def _log(x: np.ndarray) -> np.ndarray:
    out = np.full_like(np.asarray(x, dtype=float), _LOG_ZERO)
    mask = np.asarray(x) > 0
    out[mask] = np.log(np.asarray(x)[mask])
    return out

def _logsumexp(a: np.ndarray, axis: Optional[int] = None):
    a = np.asarray(a, dtype=float)
    if axis is None:
        a_max = np.max(a)
        if not np.isfinite(a_max):
            a_max = 0.0
        return float(np.log(np.sum(np.exp(a - a_max))) + a_max)
    a_max = np.max(a, axis=axis, keepdims=True)
    a_max = np.where(np.isfinite(a_max), a_max, 0.0)
    out = np.log(np.sum(np.exp(a - a_max), axis=axis, keepdims=True)) + a_max
    return np.squeeze(out, axis=axis)

def _gaussian_log_prob(
        X: np.ndarray,
        mean: np.ndarray,
        cov: np.ndarray) -> np.ndarray:
    d = mean.shape[0]
    diff = X - mean
    cov_sym = 0.5 * (cov + cov.T)
    pinv = np.linalg.pinv(cov_sym)
    eigvals = np.linalg.eigvalsh(cov_sym)
    pos = eigvals[eigvals > 1e-12]
    if pos.size == 0:
        logdet = np.log(1e-12) * d
    else:
        logdet = float(np.sum(np.log(pos)))
        if pos.size < d:
            logdet += (d - pos.size) * np.log(1e-12)
    maha = np.einsum("ti,ij,tj->t", diff, pinv, diff)
    return -0.5 * (d * np.log(2.0 * np.pi) + logdet + maha)

@dataclass
# Learned HMM parameters (priors, transitions, emissions).
class HMMParameters:
    log_pi: np.ndarray
    log_A: np.ndarray
    means: np.ndarray
    covs: np.ndarray

# Gaussian HMM constrained to Lag->Growth->Plateau.
class LeftToRightGaussianHMM:

    def __init__(self, config: HMMConfig, seed: int):
        self.cfg = config
        self.S = config.n_states
        self.d = config.n_features
        self.rng = np.random.default_rng(seed)
        self.params: Optional[HMMParameters] = None

    def _structural_log_mask(self) -> np.ndarray:
        mask = np.full((self.S, self.S), _LOG_ZERO)
        for i in range(self.S):
            mask[i, i] = 0.0
            if i + 1 < self.S:
                mask[i, i + 1] = 0.0
        return mask

    def _init_params(self, X: np.ndarray) -> HMMParameters:
        S, d = self.S, self.d
        log_pi = np.full(S, _LOG_ZERO)
        log_pi[0] = 0.0
        A = np.zeros((S, S))
        for i in range(S):
            if i < S - 1:
                stay = 0.9 + 0.05 * self.rng.random()
                A[i, i] = stay
                A[i, i + 1] = 1.0 - stay
            else:
                A[i, i] = 1.0
        log_A = _log(A) + self._structural_log_mask()
        log_A = self._normalize_log_rows(log_A)
        means = np.zeros((S, d))
        for j in range(d):
            qs = np.quantile(X[:, j], np.linspace(0.15, 0.85, S))
            means[:, j] = qs
        means += self.rng.normal(0.0, 0.02, size=means.shape)
        base_var = np.var(X, axis=0) + self.cfg.covariance_regularization
        covs = np.zeros((S, d, d))
        for s in range(S):
            covs[s] = np.diag(np.maximum(base_var, self.cfg.min_variance))
        return HMMParameters(log_pi=log_pi, log_A=log_A, means=means, covs=covs)

    @staticmethod
    def _normalize_log_rows(log_M: np.ndarray) -> np.ndarray:
        norm = _logsumexp(log_M, axis=1)
        return log_M - norm[:, None]

    def _log_emission(
            self,
            X: np.ndarray,
            params: HMMParameters) -> np.ndarray:
        T = X.shape[0]
        logB = np.empty((T, self.S))
        for s in range(self.S):
            logB[:, s] = _gaussian_log_prob(X, params.means[s], params.covs[s])
        return logB

    def _forward(
            self,
            logB: np.ndarray,
            params: HMMParameters) -> Tuple[np.ndarray, float]:
        T = logB.shape[0]
        log_alpha = np.full((T, self.S), _LOG_ZERO)
        log_alpha[0] = params.log_pi + logB[0]
        logA = params.log_A
        for t in range(1, T):
            m = log_alpha[t - 1][:, None] + logA
            log_alpha[t] = _logsumexp(m, axis=0) + logB[t]
        loglik = _logsumexp(log_alpha[-1])
        return log_alpha, float(loglik)

    def _backward(
            self,
            logB: np.ndarray,
            params: HMMParameters) -> np.ndarray:
        T = logB.shape[0]
        log_beta = np.full((T, self.S), _LOG_ZERO)
        log_beta[-1] = 0.0
        logA = params.log_A
        for t in range(T - 2, -1, -1):
            m = logA + (logB[t + 1] + log_beta[t + 1])[None, :]
            log_beta[t] = _logsumexp(m, axis=1)
        return log_beta

    def _e_step(
            self,
            X: np.ndarray,
            params: HMMParameters):
        logB = self._log_emission(X, params)
        log_alpha, loglik = self._forward(logB, params)
        log_beta = self._backward(logB, params)
        log_gamma = log_alpha + log_beta
        log_gamma -= _logsumexp(log_gamma, axis=1)[:, None]
        gamma = np.exp(log_gamma)
        T = X.shape[0]
        log_xi_sum = np.full((self.S, self.S), _LOG_ZERO)
        for t in range(T - 1):
            term = (log_alpha[t][:, None] + params.log_A
                    + (logB[t + 1] + log_beta[t + 1])[None, :])
            term -= loglik
            log_xi_sum = np.logaddexp(log_xi_sum, term)
        return gamma, log_xi_sum, loglik

    def _log_emission_batch(
            self,
            Xb: np.ndarray,
            params: HMMParameters) -> np.ndarray:
        N, T, d = Xb.shape
        flat = Xb.reshape(N * T, d)
        logB = np.empty((N * T, self.S))
        for s in range(self.S):
            logB[:, s] = _gaussian_log_prob(flat, params.means[s], params.covs[s])
        return logB.reshape(N, T, self.S)

    def _forward_batch(
            self,
            logB: np.ndarray,
            params: HMMParameters) -> Tuple[np.ndarray, np.ndarray]:
        N, T, S = logB.shape
        logA = params.log_A
        log_alpha = np.full((N, T, S), _LOG_ZERO)
        log_alpha[:, 0, :] = params.log_pi[None, :] + logB[:, 0, :]
        for t in range(1, T):
            m = log_alpha[:, t - 1, :][:, :, None] + logA[None, :, :]
            log_alpha[:, t, :] = _logsumexp(m, axis=1) + logB[:, t, :]
        loglik = _logsumexp(log_alpha[:, -1, :], axis=1)
        return log_alpha, loglik

    def _backward_batch(
            self,
            logB: np.ndarray,
            params: HMMParameters) -> np.ndarray:
        N, T, S = logB.shape
        logA = params.log_A
        log_beta = np.full((N, T, S), _LOG_ZERO)
        log_beta[:, -1, :] = 0.0
        for t in range(T - 2, -1, -1):
            nxt = (logB[:, t + 1, :] + log_beta[:, t + 1, :])[:, None, :]
            m = logA[None, :, :] + nxt
            log_beta[:, t, :] = _logsumexp(m, axis=2)
        return log_beta

    def _e_step_batch(
            self,
            Xb: np.ndarray,
            params: HMMParameters):
        S, d = self.S, self.d
        N, T, _ = Xb.shape
        logB = self._log_emission_batch(Xb, params)
        log_alpha, loglik = self._forward_batch(logB, params)
        log_beta = self._backward_batch(logB, params)
        total_ll = float(loglik.sum())
        log_gamma = log_alpha + log_beta
        log_gamma -= _logsumexp(log_gamma, axis=2)[:, :, None]
        gamma = np.exp(log_gamma)
        gamma_sum = gamma.sum(axis=(0, 1))
        gamma_first_lin = gamma[:, 0, :].sum(axis=0)
        gamma_notlast_lin = gamma[:, :-1, :].sum(axis=(0, 1))
        mean_acc = np.einsum("nts,ntd->sd", gamma, Xb)
        cov_acc = np.zeros((S, d, d))
        for s in range(S):
            diff = Xb - params.means[s]
            w = gamma[:, :, s]
            wd = w[:, :, None] * diff
            cov_acc[s] = np.einsum("ntd,nte->de", wd, diff)
        logA = params.log_A
        a = log_alpha[:, :-1, :][:, :, :, None]
        b = (logB[:, 1:, :] + log_beta[:, 1:, :])[:, :, None, :]
        term = a + logA[None, None, :, :] + b
        term -= loglik[:, None, None, None]
        flat = term.reshape(-1, S, S)
        log_xi_total = _logsumexp(flat, axis=0)
        return (gamma_sum, mean_acc, cov_acc, gamma_first_lin,
                gamma_notlast_lin, log_xi_total, total_ll)

    def _train_single_restart(
            self,
            sequences: List[np.ndarray]) -> Tuple[HMMParameters, float]:
        X_all = np.vstack(sequences)
        params = self._init_params(X_all)
        struct_mask = self._structural_log_mask()
        prev_ll = -np.inf
        lengths = {seq.shape[0] for seq in sequences}
        batched = len(lengths) == 1
        Xb = np.stack(sequences, axis=0) if batched else None
        log = get_logger("hmm")

        for it in range(self.cfg.max_iter):
            S, d = self.S, self.d
            if batched:
                (gamma_sum, mean_acc, cov_acc, gamma_first_lin,
                 gamma_notlast_lin, log_xi_total, total_ll) = \
                    self._e_step_batch(Xb, params)
                gamma_first = _log(gamma_first_lin)
                log_gamma_notlast = _log(gamma_notlast_lin)
            else:
                gamma_sum = np.zeros(S)
                gamma_first = np.full(S, _LOG_ZERO)
                mean_acc = np.zeros((S, d))
                cov_acc = np.zeros((S, d, d))
                log_xi_total = np.full((S, S), _LOG_ZERO)
                log_gamma_notlast = np.full(S, _LOG_ZERO)
                total_ll = 0.0
                for seq in sequences:
                    gamma, log_xi_sum, ll = self._e_step(seq, params)
                    total_ll += ll
                    gamma_sum += gamma.sum(axis=0)
                    gamma_first = np.logaddexp(gamma_first, _log(gamma[0]))
                    mean_acc += gamma.T @ seq
                    for s in range(S):
                        diff = seq - params.means[s]
                        cov_acc[s] += (gamma[:, s][:, None] * diff).T @ diff
                    log_xi_total = np.logaddexp(log_xi_total, log_xi_sum)
                    log_gamma_notlast = np.logaddexp(
                        log_gamma_notlast, _log(gamma[:-1].sum(axis=0)))

            log_pi = _log(np.maximum(
                np.exp(gamma_first - _logsumexp(gamma_first)), 1e-12))
            log_pi[1:] = _LOG_ZERO
            log_pi = log_pi - _logsumexp(log_pi)

            log_A = log_xi_total - log_gamma_notlast[:, None]
            log_A = log_A + struct_mask
            A = np.exp(log_A)
            allowed = np.exp(struct_mask) > 0
            A = np.where(allowed, A + self.cfg.transition_pseudocount, 0.0)
            row_sums = A.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1.0
            A = A / row_sums
            log_A = _log(A)

            means = np.zeros((S, d))
            covs = np.zeros((S, d, d))
            for s in range(S):
                denom = gamma_sum[s] if gamma_sum[s] > 1e-12 else 1e-12
                means[s] = mean_acc[s] / denom
                cov = cov_acc[s] / denom
                cov = 0.5 * (cov + cov.T)
                cov += np.eye(d) * self.cfg.covariance_regularization
                diag = np.diag(cov).copy()
                diag = np.maximum(diag, self.cfg.min_variance)
                np.fill_diagonal(cov, diag)
                covs[s] = cov

            params = HMMParameters(log_pi=log_pi, log_A=log_A,
                                   means=means, covs=covs)

            if it > 0 and abs(total_ll - prev_ll) < self.cfg.tol * (
                    1 + abs(prev_ll)):
                prev_ll = total_ll
                break
            prev_ll = total_ll

        return params, prev_ll

    def fit(self, sequences: List[np.ndarray]) -> "LeftToRightGaussianHMM":
        log = get_logger("hmm")
        best_ll = -np.inf
        best_params: Optional[HMMParameters] = None
        for r in range(self.cfg.n_restarts):
            self.rng = np.random.default_rng(
                int(self.rng.integers(0, 2 ** 31 - 1)) + r)
            params, ll = self._train_single_restart(sequences)
            log.info("  HMM restart %d/%d : log-likelihood=%.3f",
                     r + 1, self.cfg.n_restarts, ll)
            if ll > best_ll:
                best_ll = ll
                best_params = params
        self.params = best_params
        log.info("HMM training complete: best log-likelihood=%.3f", best_ll)
        return self

    def viterbi(self, X: np.ndarray) -> np.ndarray:
        assert self.params is not None
        p = self.params
        T = X.shape[0]
        logB = self._log_emission(X, p)
        log_delta = np.full((T, self.S), _LOG_ZERO)
        psi = np.zeros((T, self.S), dtype=int)
        log_delta[0] = p.log_pi + logB[0]
        for t in range(1, T):
            for j in range(self.S):
                seq = log_delta[t - 1] + p.log_A[:, j]
                psi[t, j] = int(np.argmax(seq))
                log_delta[t, j] = np.max(seq) + logB[t, j]
        path = np.zeros(T, dtype=int)
        path[-1] = int(np.argmax(log_delta[-1]))
        for t in range(T - 2, -1, -1):
            path[t] = psi[t + 1, path[t + 1]]
        return path

def _normalized_d1(curve: Curve) -> np.ndarray:
    d1 = curve.d1
    if d1 is None:
        raise RuntimeError("Derivatives not computed")
    pos_max = float(np.max(d1)) if np.max(d1) > 0 else 1.0
    scaled = d1 / max(pos_max, 1e-9)
    return np.clip(scaled, -0.05, 1.05)

def _build_observation(curve: Curve) -> np.ndarray:
    sig = curve.norm_signal
    d1 = _normalized_d1(curve)
    d2 = curve.d2
    d2 = d2 / (np.std(d2) + 1e-9)
    return np.column_stack([sig, d1, d2])

def _monotone_left_to_right(path: np.ndarray, S: int) -> np.ndarray:
    # Force the Viterbi path to never move backwards (Lag->Growth->Plateau only).
    out = path.copy()
    for t in range(1, out.shape[0]):
        if out[t] < out[t - 1]:
            out[t] = out[t - 1]
    return np.clip(out, 0, S - 1)

def _enforce_three_phases(
        labels: np.ndarray,
        signal: np.ndarray,
        min_points: int) -> np.ndarray:
    # Guarantee every curve has all three phases, each at least min_points long.
    # Left-to-right labeling is fully determined by two boundaries b1 <= b2.
    N = labels.shape[0]
    growth_idx = np.where(labels >= 1)[0]
    plateau_idx = np.where(labels >= 2)[0]
    b1 = int(growth_idx[0]) if growth_idx.size else N
    b2 = int(plateau_idx[0]) if plateau_idx.size else N
    # If the HMM skipped a phase, fall back to sigmoid shape (10%/90% crossings).
    need_fallback = (b1 >= N) or (b2 >= N) or (b2 - b1) < 1
    if need_fallback:
        smooth = _smooth_for_geometry(signal)
        rng = float(smooth.max() - smooth.min())
        if rng > 1e-9:
            frac = (smooth - smooth.min()) / rng
            t10 = np.where(frac >= 0.10)[0]
            t90 = np.where(frac >= 0.90)[0]
            if b1 >= N:
                b1 = int(t10[0]) if t10.size else N // 3
            if b2 >= N:
                b2 = int(t90[0]) if t90.size else (2 * N) // 3
        else:
            b1, b2 = N // 3, (2 * N) // 3
    # Clamp boundaries so each phase keeps at least min_points samples.
    b1 = max(min_points, min(b1, N - 2 * min_points))
    b2 = max(b1 + min_points, min(b2, N - min_points))
    out = np.zeros(N, dtype=int)
    out[b1:b2] = 1
    out[b2:] = 2
    return out

# Train the global HMM and label phases per curve.
def detect_phases(
        curves: List[Curve],
        config: PipelineConfig) -> LeftToRightGaussianHMM:
    log = get_logger("hmm")
    # Build [signal, d1, d2] observation sequences for the global HMM.
    observations = [_build_observation(c) for c in curves]
    log.info(
        "Training global HMM on %d sequences (%d total observations)",
        len(observations), sum(o.shape[0] for o in observations))
    model = LeftToRightGaussianHMM(config.hmm, seed=config.seed)
    model.fit(observations)
    # Minimum points per phase derived from the configured fraction.
    counts = np.zeros(3)
    for curve, X in zip(curves, observations):
        N = X.shape[0]
        min_pts = max(int(round(config.hmm.min_phase_fraction * N)), 3)
        labels = model.viterbi(X)
        labels = _monotone_left_to_right(labels, config.hmm.n_states)
        # Force all three phases to appear with a minimum duration each.
        labels = _enforce_three_phases(labels, curve.norm_signal, min_pts)
        curve.phase_labels = labels
        for s in range(3):
            counts[s] += int(np.sum(labels == s))
    total = counts.sum()
    if total > 0:
        log.info(
            "Global phase occupancy: Lag=%.1f%%, Growth=%.1f%%, Plateau=%.1f%%",
            100 * counts[0] / total, 100 * counts[1] / total,
            100 * counts[2] / total)
    return model

# Assign inverse-frequency weights from phase labels.
def compute_phase_weights(
        curves: List[Curve],
        config: PipelineConfig) -> None:
    log = get_logger("weighting")
    wc = config.weighting
    S = config.hmm.n_states
    table_acc = np.zeros(S)
    n_curves = 0
    for c in curves:
        if c.phase_labels is None:
            raise RuntimeError(f"Curve {c.sample_id} has no phase labels")
        labels = c.phase_labels
        N = int(labels.shape[0])
        counts = np.zeros(S)
        for k in range(S):
            counts[k] = int(np.sum(labels == k))
        smoothed = counts + wc.smoothing
        weight_table = (N + S * wc.smoothing) / (S * smoothed)
        w = weight_table[labels]
        if wc.normalize_to_mean_one:
            mean_w = float(np.mean(w))
            if mean_w > 0:
                w = w / mean_w
                weight_table = weight_table / mean_w
        c.phase_weight = w
        table_acc += weight_table
        n_curves += 1
    mean_table = table_acc / max(n_curves, 1)
    log.info(
        "Phase weights (per-curve inverse-frequency): mean across curves "
        "Lag=%.3f, Growth=%.3f, Plateau=%.3f",
        mean_table[0], mean_table[1], mean_table[2])

def _safe_name(curve: Curve) -> str:
    return curve.sample_id.replace("/", "_").replace(" ", "_")

def _group_dir(
        curve: Curve,
        root: Path,
        config: PipelineConfig,
        stage: str) -> Path:
    rel = config.layout.group_relpath(
        curve.metadata.protein_type, curve.metadata.mutation_type)
    return root / rel / stage

# Create the full Processed_Data folder structure.
def prepare_output_tree(config: PipelineConfig) -> Path:
    log = get_logger("orchestrator")
    root = config.output_root / config.layout.root_name
    groups = [
        ("ABeta40", "Wild_Type"),
        ("ABeta40", "Single"),
        ("ABeta42", "Wild_Type"),
        ("ABeta42", "Single"),
        ("ABeta42", "Double"),
    ]
    for protein, mutation in groups:
        for sub in config.layout.group_subdirs(protein, mutation):
            (root / sub).mkdir(parents=True, exist_ok=True)
    for sub in config.layout.shared_subdirs():
        (root / sub).mkdir(parents=True, exist_ok=True)
    log.info("Output tree ready at %s", root)
    return root

# Write raw/replicate curves to Augmentation folders.
def write_augmentation(
        curves: List[Curve],
        root: Path,
        config: PipelineConfig) -> None:
    log = get_logger("export")
    n_orig = n_rep = 0
    for c in curves:
        if not config.layout.group_has_augmentation(
                c.metadata.protein_type, c.metadata.mutation_type):
            continue
        out = _group_dir(c, root, config, config.layout.augmentation)
        pd.DataFrame({
            "time": c.raw_time,
            "signal": c.raw_signal,
        }).to_csv(out / f"{_safe_name(c)}.csv", index=False)
        if c.metadata.replicate_flag:
            n_rep += 1
        else:
            n_orig += 1
    log.info("Wrote augmentation: %d originals, %d replicates", n_orig, n_rep)

# Write interpolated curves to Interpolation folders.
def write_interpolation(
        curves: List[Curve],
        root: Path,
        config: PipelineConfig) -> None:
    log = get_logger("export")
    for c in curves:
        out = _group_dir(c, root, config, config.layout.interpolation)
        pd.DataFrame({
            "interp_time": c.interp_time,
            "interp_signal": c.interp_signal,
        }).to_csv(out / f"{_safe_name(c)}.csv", index=False)
    log.info("Wrote interpolation for %d curves", len(curves))

# Write normalized curves to Normalization folders.
def write_normalization(
        curves: List[Curve],
        root: Path,
        config: PipelineConfig) -> None:
    log = get_logger("export")
    for c in curves:
        out = _group_dir(c, root, config, config.layout.normalization)
        pd.DataFrame({
            "norm_time": c.norm_time,
            "norm_signal": c.norm_signal,
        }).to_csv(out / f"{_safe_name(c)}.csv", index=False)
    log.info("Wrote normalization for %d curves", len(curves))

# Write phase labels and weights to Weighting folders.
def write_weighting(
        curves: List[Curve],
        root: Path,
        config: PipelineConfig) -> None:
    log = get_logger("export")
    for c in curves:
        out = _group_dir(c, root, config, config.layout.weighting)
        # Export phase_label alongside the weight (0=Lag, 1=Growth, 2=Plateau).
        pd.DataFrame({
            "norm_time": c.norm_time,
            "phase_label": c.phase_labels.astype(int),
            "phase_weight": c.phase_weight,
        }).to_csv(out / f"{_safe_name(c)}.csv", index=False)
    log.info("Wrote weighting for %d curves", len(curves))

# Write the final PINN-ready CSV per sample.
def write_pinns_ready(
        curves: List[Curve],
        root: Path,
        config: PipelineConfig) -> None:
    log = get_logger("export")
    for c in curves:
        out = _group_dir(c, root, config, config.layout.pinns_ready)
        n = len(c.norm_time)
        # Final PINN inputs plus the integer phase_label for reference.
        pd.DataFrame({
            "sample_id": [c.sample_id] * n,
            "norm_time": c.norm_time,
            "norm_signal": c.norm_signal,
            "phase_label": c.phase_labels.astype(int),
            "phase_weight": c.phase_weight,
        }).to_csv(out / f"{_safe_name(c)}.csv", index=False)
    log.info("Wrote PINNs_Ready for %d curves", len(curves))

# Write the single global metadata.csv.
def write_metadata(
        curves: List[Curve],
        root: Path,
        config: PipelineConfig) -> None:
    log = get_logger("export")
    rows = []
    for c in curves:
        m = c.metadata
        # t_max: total experiment duration in minutes (from interpolated time axis)
        # Required by PINN to convert normalised kinetic rates to physical units
        t_max_val = float(c.interp_time[-1]) if c.interp_time is not None else None
        rows.append({
            "sample_id": c.sample_id,
            "protein_type": m.protein_type,
            "mutation_type": m.mutation_type,
            "snr": m.snr,
            "concentration": m.concentration,
            "temperature": m.temperature,
            "pH": m.ph,
            "seeded": m.is_seeded,
            "t_max": t_max_val,
        })
    out = root / config.layout.metadata
    pd.DataFrame(rows).to_csv(out / "metadata.csv", index=False)
    log.info("Wrote metadata.csv for %d curves", len(curves))

# Run all stages end to end and write every output.
def run_pipeline(
        input_root: Path,
        output_root: Path,
        seed: int = GLOBAL_SEED) -> dict:
    config = PipelineConfig(
        input_root=Path(input_root),
        output_root=Path(output_root),
        seed=seed,
    )
    out_root = config.output_root / config.layout.root_name
    out_root.mkdir(parents=True, exist_ok=True)
    configure_logging()
    log = get_logger("orchestrator")

    np.random.seed(config.seed)
    t_start = _time.time()

    log.info("=" * 70)
    log.info("AMYLOID AGGREGATION KINETICS PREPROCESSING PIPELINE")
    log.info("seed=%d | input=%s | output=%s", config.seed, input_root, out_root)
    log.info("=" * 70)

    root = prepare_output_tree(config)

    log.info("[1/8] Parsing and validating data ...")
    curves, rejections = parse_dataset(config)
    if not curves:
        raise RuntimeError("No valid curves parsed; aborting.")

    log.info("[2/8] Generating synthetic replicates ...")
    curves, audits = generate_replicates(curves, config)

    log.info("[3/8] PCHIP interpolation -> %d points ...",
             config.interpolation.n_points)
    interpolate_all(curves, config)

    log.info("[4/8] Normalisation (time and signal to [0,1]) + SNR ...")
    normalize_all(curves, config)

    log.info("[5/8] Derivative computation (internal) ...")
    compute_all_derivatives(curves, config)

    log.info("[6/8] HMM phase detection (global, multi-restart Baum-Welch) ...")
    detect_phases(curves, config)

    log.info("[7/8] Phase weighting (inverse-frequency) ...")
    compute_phase_weights(curves, config)

    log.info("Writing stage outputs ...")
    write_augmentation(curves, root, config)
    write_interpolation(curves, root, config)
    write_normalization(curves, root, config)
    write_weighting(curves, root, config)
    write_pinns_ready(curves, root, config)

    log.info("[8/8] Metadata ...")
    write_metadata(curves, root, config)

    elapsed = _time.time() - t_start
    n_orig = sum(1 for c in curves if not c.metadata.replicate_flag)
    n_rep = sum(1 for c in curves if c.metadata.replicate_flag)
    n_accepted = sum(1 for a in audits if a.accepted)
    n_failed = sum(1 for a in audits if not a.accepted)

    log.info("=" * 70)
    log.info("PIPELINE COMPLETE in %.1fs", elapsed)
    log.info("Curves: %d total (%d original, %d replicate)",
             len(curves), n_orig, n_rep)
    log.info("Replicate audits: %d accepted, %d rejected", n_accepted, n_failed)
    log.info("Rejected input files: %d", len(rejections))
    log.info("Outputs under: %s", root)
    log.info("=" * 70)

    return {
        "total_curves": len(curves),
        "originals": n_orig,
        "replicates": n_rep,
        "rejected_files": len(rejections),
        "accepted_replicate_audits": n_accepted,
        "failed_replicate_audits": n_failed,
        "elapsed_seconds": elapsed,
        "output_root": str(root),
    }

def _build_arg_parser():
    import argparse
    p = argparse.ArgumentParser(
        description="Amyloid aggregation kinetics PINN preprocessing pipeline.")
    p.add_argument(
        "--input", default="Sigmoid Files",
        help="Input root containing ABeta40/ and ABeta42/ subdirectories.")
    p.add_argument(
        "--output", default=".",
        help="Output root; Processed_Data/ is created inside it.")
    p.add_argument(
        "--seed", type=int, default=GLOBAL_SEED,
        help=f"Random seed for reproducibility (default: {GLOBAL_SEED}).")
    return p

if __name__ == "__main__":
    args = _build_arg_parser().parse_args()
    run_pipeline(args.input, args.output, seed=args.seed)


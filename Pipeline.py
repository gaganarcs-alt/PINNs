"""
Pipeline.py — Minimal PINN preprocessing for amyloid aggregation kinetics.

Processing order per curve:
  parse raw → augment raw → interpolate (PCHIP, 120 pts) → global-normalize →
  detect phases → compute derivatives → write PhysicsReady CSV (15 columns)
"""
from __future__ import annotations

import hashlib, logging, re, shutil, warnings
from itertools import cycle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.linalg import lstsq

try:
    import ruptures as rpt
    HAS_RUPTURES = True
except ImportError:
    HAS_RUPTURES = False

warnings.filterwarnings("ignore", category=RuntimeWarning)

INPUT_ROOT   = Path("Sigmoid Files")
OUTPUT_ROOT  = Path("Processed Data Files")
N_INTERP     = 120
BASE_AUG     = 5
MAX_AUG      = 60
AUG_SEED     = 42
SNR_FLOOR    = 3.0
GLOBAL_SEED  = 42
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
EPS          = 1e-9

# Non-protein sub-directories of INPUT_ROOT that must be skipped
SKIP_INPUT_DIRS = {"Borderline"}

UNIT_TO_MIN: dict[str, float] = {
    "minutes": 1.0, "minute": 1.0, "min": 1.0, "hours": 60.0, "hour": 60.0,
    "hr": 60.0, "h": 60.0, "days": 1440.0, "day": 1440.0, "d": 1440.0,
    "seconds": 1/60, "second": 1/60, "sec": 1/60, "s": 1/60,
}
UNIT_TO_uM: dict[str, float] = {
    "m": 1e6, "mm": 1e3, "um": 1.0, "µm": 1.0, "micromolar": 1.0,
    "microm": 1.0, "nm": 1e-3, "pm": 1e-6,
}

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-7s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

def _sf(v, d=float("nan")):
    """Safe float cast; returns d on failure or non-finite."""
    try:
        f = float(v)
        return f if np.isfinite(f) else d
    except Exception:
        return d

def _conc(text):
    """Parse a concentration string to µM, or None."""
    if not isinstance(text, str):
        return None
    m = re.search(r"([\d.]+)\s*(microM|micromolar|µM|uM|mM|nM|pM|M)\b", text, re.I)
    return float(m.group(1)) * UNIT_TO_uM.get(m.group(2).lower(), 1.0) if m else None

def parse_csv(path: Path):
    """Read a CPAD CSV → (x_min, y_raw, unit_str, src_dict) or None."""
    try:
        raw = pd.read_csv(path)
        if "value" not in raw.columns or "yvalue" not in raw.columns:
            return None
        row = raw.iloc[0]
        x = np.array([float(v) for v in str(row["value"]).split(",")])
        y = np.array([float(v) for v in str(row["yvalue"]).split(",")])
        unit = re.sub(r"[^a-z]", "", str(row.get("unit", "minutes")).strip().lower())
        x = x * UNIT_TO_MIN.get(unit, 1.0)
        y = np.clip(y, 0.0, None)
        return (x, y, unit, row.to_dict()) if len(x) >= 6 and len(x) == len(y) else None
    except Exception:
        return None


def _aug_once(x, y, rng, snr, lag_frac, plat_frac):
    """Amplitude scale, AR(1) noise, baseline drift, photobleach, time warp — on raw signal."""
    n = len(y); scale = float(y.max()) + EPS; snr_s = max(_sf(snr, 5.0), 1.0)

    amp = rng.uniform(0.93, 1.07)
    het = (0.015 / snr_s) * (0.5 + 0.5 * y * amp / (scale * amp + EPS))
    w   = rng.normal(0.0, 1.0, n); phi = rng.uniform(0.5, 0.85)
    ar  = np.zeros(n); ar[0] = w[0]
    for i in range(1, n):
        ar[i] = phi * ar[i-1] + np.sqrt(max(1.0 - phi**2, EPS)) * w[i]
    ar *= het

    da = rng.uniform(0.0, 0.008) * scale; dt = rng.uniform(0.3, 1.0) * (x[-1] - x[0] + EPS)
    bl = da * np.exp(-x / dt)
    pb = scale * rng.uniform(0.0, 0.003) * np.linspace(0.0, 1.0, n)

    u = np.linspace(0.0, 1.0, n); ww = rng.uniform(0.0, 0.04); ctr = rng.uniform(0.25, 0.75)
    uw = np.clip(u + ww * np.sin(np.pi * (u - ctr)), 0.0, 1.0)
    xw = x[0] + uw * (x[-1] - x[0])

    xu, iu = np.unique(np.sort(x), return_index=True); yu = y[iu]
    yn = (PchipInterpolator(xu, yu)(xw) if len(xu) >= 3 else np.interp(xw, xu, yu))
    yn = np.clip(yn * amp + ar + bl - pb, 0.0, None)

    li = max(0, min(int(lag_frac * n), n - 1)); pi = max(0, min(int(plat_frac * n), n - 1))
    if li > 1:
        yn[:li] = np.clip(yn[:li], 0.0, float(y[li]) * amp * 1.5 + EPS)
    if pi < n - 1:
        pm = float(y[pi:].mean()) * amp + EPS
        yn[pi:] = np.clip(yn[pi:], pm * 0.5, pm * 1.5)
    return xw, yn


def _shape_ok(y):
    """Return True if y has plausible sigmoid shape."""
    n = len(y); yn = (y - y.min()) / (y.max() - y.min() + EPS)
    mid = yn[n//3: 2*n//3]; tail = yn[int(0.80*n):]
    return (float(mid.max() - mid.min()) > 0.15
            and np.argmax(yn) > n * 0.35
            and float(tail.max() - tail.min()) < 0.30)


def make_augments(x, y, n_aug, stem, snr, lag_frac, plat_frac):
    """Generate n_aug augmented raw-signal variants with up to 4 shape-check draws each."""
    h   = int(hashlib.sha256(f"{stem}_aug".encode()).hexdigest(), 16) & 0xFFFFFFFF
    rng = np.random.default_rng([AUG_SEED, h])
    out = []
    for _ in range(n_aug):
        best = None
        for _ in range(4):
            ax, ay = _aug_once(x.copy(), y.copy(), rng, snr, lag_frac, plat_frac)
            if best is None or _shape_ok(ay):
                best = (ax, ay)
            if _shape_ok(ay):
                break
        out.append(best)
    return out


def interpolate_xy(x, y):
    """PCHIP interpolation to exactly N_INTERP uniform points."""
    o = np.argsort(x); x, y = x[o], np.clip(y[o], 0.0, None)
    _, u = np.unique(x, return_index=True); x, y = x[u], y[u]
    xi = np.linspace(x.min(), x.max(), N_INTERP)
    return xi, np.clip(PchipInterpolator(x, y)(xi) if len(x) >= 3 else np.interp(xi, x, y), 0.0, None)


def compute_snr(y):
    """Baseline MAD SNR using bottom-10% points as noise reference."""
    if len(y) < 4:
        return float("nan")
    mask = y <= np.percentile(y, 10.0)
    if not mask.any():
        return float("nan")
    b = y[mask]; bl = float(np.median(b)); mad = float(np.median(np.abs(b - bl)))
    return float((y.max() - bl) / (1.4826 * mad)) if mad > EPS else float("nan")


def detect_phases(x, y):
    """Lag/growth/plateau via PELT changepoint detection; returns phases + Gaussian soft probs."""
    n = len(y); floor = max(3, n // 20)
    if HAS_RUPTURES:
        try:
            k = max(3, n // 20)
            ys = np.convolve(y, np.ones(k)/k, mode="same")
            pen = max(float(ys.std()) * 2.0, float(ys.max()-ys.min()) * 0.05, 1.0)
            bkps = sorted(b for b in rpt.Pelt(model="rbf", min_size=3)
                          .fit(ys.reshape(-1,1)).predict(pen=pen) if b < n)
            if len(bkps) < 2:
                bkps = sorted(b for b in rpt.Binseg(model="l2")
                              .fit(ys.reshape(-1,1)).predict(n_bkps=2) if b < n)
            lag_end  = int(bkps[0]) if bkps else n // 3
            plat_beg = int(bkps[1]) if len(bkps) >= 2 else 2 * n // 3
        except Exception:
            lag_end, plat_beg = n // 3, 2 * n // 3
    else:
        dy = np.gradient(y, x); dm = float(dy.max())
        lag_end  = int((dy < 0.10*dm).nonzero()[0][0]) if dm > EPS and (dy < 0.10*dm).any() else n//3
        plat_beg = int((dy < 0.05*dm).nonzero()[0][-1]) if dm > EPS and (dy < 0.05*dm).any() else 2*n//3

    lag_end  = max(floor, min(lag_end,  n - 2*floor))
    plat_beg = max(lag_end + floor, min(plat_beg, n - floor))
    phases   = np.empty(n, dtype=object)
    phases[:lag_end] = "lag"; phases[lag_end:plat_beg] = "growth"; phases[plat_beg:] = "plateau"

    idx = np.arange(n, dtype=float); sig = max(float(n) * 0.10, float(floor))
    def G(mu): return np.exp(-0.5 * ((idx - mu) / sig) ** 2)
    pl, pg, pp = G(lag_end/2.0), G((lag_end+plat_beg)/2.0), G((plat_beg+n)/2.0)
    pl[:lag_end] *= 2.0; pg[lag_end:plat_beg] *= 2.0; pp[plat_beg:] *= 2.0
    stk = np.stack([pl, pg, pp], axis=1)
    stk /= np.maximum(stk.sum(axis=1, keepdims=True), EPS)
    return phases, stk, lag_end, plat_beg


def compute_derivatives(x, y, probs):
    """Phase-adaptive local polynomial regression (degree 4) for dm/dt and d²m/dt²."""
    n = len(x); xr = float(x[-1] - x[0]); dm = np.zeros(n); d2 = np.zeros(n)
    if xr <= EPS:
        return dm, d2
    WIN = {"lag": 0.18, "growth": 0.07, "plateau": 0.22}; P = 4
    for i in range(n):
        hw = max((float(probs[i,0])*WIN["lag"] + float(probs[i,1])*WIN["growth"]
                  + float(probs[i,2])*WIN["plateau"]) * xr, 0.04 * xr)
        mask = np.abs(x - x[i]) <= hw
        if mask.sum() < P + 2:
            idx = np.argsort(np.abs(x - x[i]))[:P+3]
            mask = np.zeros(n, bool); mask[idx] = True
        xw = (x[mask] - x[i]) / (hw + EPS); yw = y[mask]
        w  = np.where(np.abs(xw) < 1.0, (1.0 - np.abs(xw)**3)**3, EPS)
        A  = np.vander(xw, N=P+1, increasing=True)
        try:
            c, _, r, _ = lstsq(A * w[:, None], yw * w, cond=1e-10)
            if r >= 2:
                dm[i] = c[1] / (hw + EPS)
                d2[i] = 2.0 * c[2] / (hw + EPS)**2 if len(c) > 2 else 0.0
        except Exception:
            pass
    return np.where(np.isfinite(dm), dm, 0.0), np.where(np.isfinite(d2), d2, 0.0)


def _rsf(x, sf=3):
    """Round x to sf significant figures."""
    if not np.isfinite(x) or x == 0.0:
        return x
    m = 10 ** (sf - 1 - int(np.floor(np.log10(abs(x)))))
    return round(x * m) / m


def make_cond_hash(m0, temp, ph, seeds):
    """Stable condition key for grouping replicates in stratified splits."""
    return "|".join([f"m0={_rsf(m0) if np.isfinite(m0) else 'NA'}",
                     f"T={_rsf(temp) if np.isfinite(temp) else 'NA'}",
                     f"ph={_rsf(ph) if np.isfinite(ph) else 'NA'}",
                     f"seeds={int(seeds)}"])


def assign_splits(df: pd.DataFrame) -> pd.DataFrame:
    """Condition-stratified 70/15/15 split; augmented rows inherit their source split."""
    df = df.copy(); df["split"] = "train"
    rng = np.random.default_rng(GLOBAL_SEED)
    for (cls, cond), grp in df.groupby(["class_label", "condition_hash"]):
        orig = np.array(grp.loc[grp["is_augmented"]==0, "source_stem"].unique(), dtype=object)
        rng.shuffle(orig); n = len(orig)
        nv = max(1, round(n * SPLIT_RATIOS["val"]))  if n >= 3 else 0
        nt = max(1, round(n * SPLIT_RATIOS["test"])) if n >= 3 else 0
        vs, ts = set(orig[:nv]), set(orig[nv:nv+nt])
        base = (df["class_label"] == cls) & (df["condition_hash"] == cond)
        df.loc[base & df["source_stem"].isin(vs), "split"] = "val"
        df.loc[base & df["source_stem"].isin(ts), "split"] = "test"
    for stem in df["source_stem"].unique():
        m = df["source_stem"] == stem
        if df.loc[m, "split"].nunique() > 1:
            src = df.loc[m & (df["is_augmented"] == 0), "split"]
            if not src.empty:
                df.loc[m, "split"] = src.iloc[0]
    return df


def collect_groups(protein_dir: Path) -> dict[str, list[Path]]:
    """Collect CSV paths by wild_type vs mutated within a protein folder."""
    g: dict[str, list[Path]] = {"wild_type": [], "mutated": []}
    for sub in sorted(protein_dir.iterdir()):
        if not sub.is_dir() or sub.resolve() == OUTPUT_ROOT.resolve():
            continue
        g["wild_type" if sub.name.lower() == "wild_type" else "mutated"].extend(sorted(sub.rglob("*.csv")))
    return g


def aug_counts(groups: dict[str, list[Path]]) -> dict[Path, int]:
    """Per-file augmentation counts to balance WT vs mutant class sizes; capped at MAX_AUG."""
    aug = {f: BASE_AUG for f in groups["wild_type"] + groups["mutated"]}
    wt, mut = groups["wild_type"], groups["mutated"]
    if not wt or not mut:
        return aug
    wt_n, mut_n = len(wt) * (1 + BASE_AUG), len(mut) * (1 + BASE_AUG)
    if wt_n == mut_n:
        return aug
    maj, mn = (wt, mut) if wt_n > mut_n else (mut, wt)
    tgt = sum(1 + aug[f] for f in maj)
    if tgt > len(mn) * (1 + MAX_AUG):
        for f in mn: aug[f] = MAX_AUG
        return aug
    need = tgt - sum(1 + aug[f] for f in mn); cyc = cycle(mn)
    for _ in range(need * 2 + len(mn) + 1):
        if need <= 0: break
        f = next(cyc)
        if aug[f] < MAX_AUG: aug[f] += 1; need -= 1
    return aug


def process_file(path: Path, n_aug: int, cls: str,
                 meta_rows: list[dict], g_median: float, g_iqr: float) -> None:
    """Full pipeline for one source CSV and its n_aug augmented variants."""
    parsed = parse_csv(path)
    if parsed is None:
        return
    x, y, unit, src = parsed

    stem  = path.stem
    m0    = _sf(_conc(str(src.get("protein_concentration", ""))), float("nan"))
    seeds = "seed" in str(src.get("additives", "")).lower()
    temp  = _sf(src.get("temperature"), float("nan"))
    ph    = _sf(src.get("ph"), float("nan"))
    cond  = make_cond_hash(m0, temp, ph, seeds)

    _, _, le, pb = detect_phases(x, y)
    lf, pf = le / max(len(y), 1), pb / max(len(y), 1)

    pairs = [(x.copy(), y.copy())] + make_augments(x, y, n_aug, stem, compute_snr(y), lf, pf)
    stems = [f"{stem}_aug0"] + [f"{stem}_aug{i+1}" for i in range(n_aug)]
    out_base = OUTPUT_ROOT / path.relative_to(INPUT_ROOT).parent / "PhysicsReady"

    snr_log = float("nan")   # SNR of original interpolated curve — used for the log line
    for (ax, ay), s in zip(pairs, stems):
        is_aug = int(s.split("_aug")[-1]) > 0
        xi, yi = interpolate_xy(ax, ay)                  # Step 3: interpolate
        snr    = compute_snr(yi)                          # consistent: always on interpolated yi
        if not is_aug:
            snr_log = snr                                 # capture for log line below
        mg     = (yi - g_median) / (g_iqr + EPS)         # Step 4: global normalize
        phases, probs, _, _ = detect_phases(xi, mg)      # Step 5: phases
        dm, d2 = compute_derivatives(xi, mg, probs)      # Step 6: derivatives

        is_flat = np.isfinite(snr) and snr < SNR_FLOOR
        n = len(xi); tnorm = (xi - xi.min()) / (xi.max() - xi.min() + EPS)
        def F(v): return np.full(n, round(v, 4) if np.isfinite(v) else float("nan"))

        out_path = out_base / f"{s}.csv"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({
            "t_norm": np.round(tnorm, 6), "t_real": np.round(xi, 4),
            "m_global": np.round(mg, 6), "dm_dt": np.round(dm, 6),
            "d2m_dt2": np.round(d2, 8), "phase": phases,
            "p_lag": np.round(probs[:,0], 4), "p_growth": np.round(probs[:,1], 4),
            "p_plateau": np.round(probs[:,2], 4),
            "data_weight": np.full(n, 0.85 if is_aug else 1.0),
            "m0_uM": F(m0), "temperature_C": F(temp), "ph": F(ph),
            "has_seeds": np.full(n, int(seeds), dtype=int),
            "is_augmented": np.full(n, int(is_aug), dtype=int),
        }).to_csv(out_path, index=False)

        meta_rows.append({
            "source_stem": stem, "aug_stem": s, "is_augmented": int(is_aug),
            "class_label": cls, "condition_hash": cond, "split": "train",
            "is_flat": int(is_flat), "snr": round(_sf(snr), 4),
            "m0_uM":  round(m0, 4) if np.isfinite(m0)   else float("nan"),
            "temperature_C": round(temp, 4) if np.isfinite(temp) else float("nan"),
            "ph":     round(ph, 4) if np.isfinite(ph)   else float("nan"),
            "has_seeds": int(seeds), "physics_ready_path": str(out_path),
        })

    log.info("[OK +%2d]  %s  SNR=%.1f  %s", n_aug, path.relative_to(INPUT_ROOT),
             snr_log if np.isfinite(snr_log) else 0.0, unit)


def main() -> None:
    """Pre-filter flat curves, compute clean global stats, then single-pass process all files."""
    if not INPUT_ROOT.is_dir():
        log.error("'%s' not found — run Sigmoid_Detector.py first.", INPUT_ROOT); raise SystemExit(1)
    if OUTPUT_ROOT.exists():
        shutil.rmtree(OUTPUT_ROOT)
    OUTPUT_ROOT.mkdir(parents=True)

    total = 0
    for pdir in sorted(d for d in INPUT_ROOT.iterdir()
                       if d.is_dir() and d.name not in SKIP_INPUT_DIRS):
        log.info("── %s ──────────────────────", pdir.name)
        groups = collect_groups(pdir)
        all_files = ([(f, "wild_type") for f in groups["wild_type"]] +
                     [(f, "mutated")   for f in groups["mutated"]])

        # Pre-filter: exclude flat/unparseable curves before computing global stats
        good, excl = [], []
        for f, cls in all_files:
            p = parse_csv(f)
            if p and compute_snr(interpolate_xy(p[0], p[1])[1]) >= SNR_FLOOR:
                good.append((f, cls))
            else:
                excl.append({"path": str(f), "class": cls})

        if excl:
            excl_path = OUTPUT_ROOT / pdir.name / "excluded.csv"
            excl_path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(excl).to_csv(excl_path, index=False)
            log.info("  Excluded (flat/unparseable): %d", len(excl))

        good_groups = {
            "wild_type": [f for f, c in good if c == "wild_type"],
            "mutated":   [f for f, c in good if c == "mutated"],
        }
        amap  = aug_counts(good_groups)
        files = [(f, amap[f], cls) for f, cls in good]

        ys_all = [yi for f, _, _ in files
                  for p in [parse_csv(f)] if p
                  for _, yi in [interpolate_xy(p[0], p[1])]]
        if ys_all:
            cat      = np.concatenate(ys_all)
            g_median = float(np.median(cat))
            g_iqr    = max(float(np.subtract(*np.percentile(cat, [75, 25]))), EPS)
        else:
            g_median, g_iqr = 0.0, 1.0
        log.info("  Global y: median=%.4f  IQR=%.4f", g_median, g_iqr)

        meta_rows: list[dict] = []
        for f, n_aug, cls in files:
            process_file(f, n_aug, cls, meta_rows, g_median, g_iqr)

        meta_df   = assign_splits(pd.DataFrame(meta_rows))
        meta_path = OUTPUT_ROOT / pdir.name / "metadata.csv"
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_df.to_csv(meta_path, index=False)
        total += len(meta_df)
        log.info("  rows=%d  flat=%d  train=%d  val=%d  test=%d",
                 len(meta_df), int(meta_df["is_flat"].sum()),
                 *(int((meta_df["split"] == s).sum()) for s in ("train", "val", "test")))

    log.info("=== Pipeline done — PhysicsReady=%d ===", total)


if __name__ == "__main__":
    main()

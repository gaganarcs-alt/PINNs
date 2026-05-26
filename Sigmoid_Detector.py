import sys
import csv
import shutil
import argparse
import warnings
import hashlib
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, train_test_split

import joblib

                                                                                 
try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

warnings.filterwarnings("ignore")

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False


LAG_MAX_MEAN     = 0.30
LAG_MAX_STD      = 0.10
PLATEAU_MIN_MEAN = 0.65
PLATEAU_MAX_STD  = 0.12
MIN_RISE_DELTA   = 0.40
MIN_LAG_PLATEAU_JUMP = 0.55

                                                                       
Y_PERCENTILE_LO = 2
Y_PERCENTILE_HI = 98

MIN_CURVE_POINTS = 6
MODEL_CACHE_PATH = ".sigmoid_model_cache.joblib"

                                   
HELDOUT_FRACTION   = 0.20
EVAL_SEEDS         = (42, 0, 1, 7, 13)
TUNED_HYPERPARAMS  = {
    "lr_C":      1.0,
    "rf_estimators": 400,
    "rf_max_depth":  8,
    "xgb_estimators": 400,
    "xgb_max_depth":  4,
    "xgb_lr":         0.05,
}
                                                                                 
GRID = {
    "lr_C":           [0.5, 1.0, 2.0],
    "rf_max_depth":   [6, 8, 10],
    "xgb_max_depth":  [3, 4, 5],
    "xgb_lr":         [0.03, 0.05, 0.1],
}


FEATURE_NAMES = [
    "boltzmann_r2", "linear_r2", "exponential_r2", "hill_r2",
    "three_phase_score", "monotonicity", "dynamic_range",
    "derivative_peakedness", "rise_symmetry",
    "baseline_low", "baseline_flatness",
    "plateau_high", "plateau_flatness",
    "smoothness", "auc_balance",
    "n_points", "lag_fraction",
    # New discriminative features
    "curvature_integral",      # |d²y/dt²| integral — high for sharp sigmoid transition
    "t10_t90_ratio",           # t₁₀/t₉₀ — high ratio signals clear lag phase
    "concentrated_derivative", # 1 − entropy(dy/dt) — high = peaked rise (sigmoid)
]


def load_ground_truth(path: Path) -> set:
    """Read T-IDs from a labels file; supports comma-separated lists,
    'Label - 239, 241, ...' format, and # comments."""
    if not path.is_file():
        return set()
    ids = set()
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0]
        chunk = line.split("-", 1)[1] if "-" in line and "T-" not in line else line
        for tok in chunk.replace(";", ",").split(","):
            tok = tok.strip().lstrip("T").lstrip("-")
            if tok.isdigit():
                ids.add(f"T-{int(tok):04d}")
    return ids


def load_curve(path: Path):
    """Load (time, intensity) and metadata from a CPAD-format CSV.
    The CPAD format stores arrays as comma-separated strings in the
    'value' (time) and 'yvalue' (fluorescence) columns."""
    try:
        rows = list(csv.DictReader(open(path)))
    except Exception:
        return None
    for r in rows:
        if r.get("entry", "").startswith("T-") and r.get("value") and r.get("yvalue"):
            try:
                t = np.array([float(x) for x in r["value"].split(",")])
                y = np.array([float(x) for x in r["yvalue"].split(",")])
                if len(t) != len(y) or len(t) < MIN_CURVE_POINTS:
                    return None
                idx = np.argsort(t)
                return {
                    "id": r["entry"], "t": t[idx], "y": y[idx],
                    "protein": r.get("protein_name", ""),
                    "mutation": r.get("mutation", ""),
                    "mutation_type": r.get("mutation_type", ""),
                }
            except Exception:
                return None
    return None


def normalize(t, y):
    """Map t -> [0,1] linearly; y -> [0,1] using robust percentiles
    so single-point outliers don't dominate the y-scaling."""
    t_n = (t - t.min()) / (t.max() - t.min() + 1e-12)
    y_lo, y_hi = np.percentile(y, Y_PERCENTILE_LO), np.percentile(y, Y_PERCENTILE_HI)
    if y_hi - y_lo < 1e-12:
        return t_n, np.zeros_like(y)
    return t_n, np.clip((y - y_lo) / (y_hi - y_lo), 0, 1)


def _r2(model_fn, t, y, p0, bounds):
    try:
        popt, _ = curve_fit(model_fn, t, y, p0=p0, bounds=bounds, maxfev=10000)
        ss_res = np.sum((y - model_fn(t, *popt)) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2) + 1e-12
        return float(max(1.0 - ss_res / ss_tot, 0.0))
    except Exception:
        return 0.0


def fit_sigmoid_r2(t, y):
    """Boltzmann sigmoid fit quality (high = sigmoid-like)."""
    A0 = float(y[: max(2, len(y)//5)].mean())
    K0 = float(y[-max(2, len(y)//5):].mean())
    t0 = float(t[np.argmin(np.abs(y - (A0 + K0)/2.0))])
    k0 = 4.0 / (t.max() - t.min() + 1e-9)
    return _r2(
        lambda t, A, K, t0, k: A + (K - A) / (1 + np.exp(-k * (t - t0))),
        t, y, [A0, K0, t0, k0],
        ([-0.5, 0.0, t.min()-0.5, 0.01], [1.5, 1.5, t.max()+0.5, 1000.0]),
    )


def fit_linear_r2(t, y):
    """Linear fit quality (high = NOT sigmoid; this is a negative signal)."""
    try:
        p = np.polyfit(t, y, 1)
        ss_res = np.sum((y - np.polyval(p, t)) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2) + 1e-12
        return float(max(1.0 - ss_res / ss_tot, 0.0))
    except Exception:
        return 0.0


def fit_exp_r2(t, y):
    """Exponential fit quality (high = pure exp growth, NOT sigmoid)."""
    return _r2(
        lambda t, a, b, c: a * np.exp(b * t) + c,
        t, y, [0.1, 1.0, float(y[0])],
        ([-2, -10, -2], [2, 10, 2]),
    )


def fit_hill_r2(t, y):
    """Hill function fit quality (alternative sigmoid form)."""
    return _r2(
        lambda t, K, n, A, B: A + (B - A) * (t**n) / (K**n + t**n + 1e-12),
        t + 1e-6, y, [0.5, 4.0, 0.0, 1.0],
        ([1e-3, 0.5, -0.5, 0.0], [10.0, 30.0, 0.5, 1.5]),
    )


def three_phase_score(t, y):
    """Brute-force search for the best lag-rise-plateau partition.
    Returns a score in [0,1] reflecting how clearly a 3-phase structure exists.
    Thresholds are defined in the CONFIGURATION block at the top of this file."""
    n = len(y)
    if n < 9:
        return 0.0
    best = 0.0
    for a in range(2, n - 4):
        for b in range(a + 2, n - 1):
            lag, rise, plat = y[:a], y[a:b+1], y[b:]
            if (lag.mean() > LAG_MAX_MEAN or lag.std() > LAG_MAX_STD or
                plat.mean() < PLATEAU_MIN_MEAN or plat.std() > PLATEAU_MAX_STD or
                rise[-1] - rise[0] < MIN_RISE_DELTA):
                continue
            jump = plat.mean() - lag.mean()
            if jump < MIN_LAG_PLATEAU_JUMP:
                continue
            score = jump * (1 - min(lag.std()/LAG_MAX_STD, 1))\
                         * (1 - min(plat.std()/PLATEAU_MAX_STD, 1))
            best = max(best, score)
    return min(best, 1.0)


def derivative_features(t, y):
    """Peakedness and t-symmetry of the rise (sigmoid: peaked + centered)."""
    if len(y) < 7:
        return 0.0, 0.0
    y_s = np.convolve(y, np.ones(3)/3.0, mode="same")
    dy = np.clip(np.gradient(y_s, t), 0, None)
    if dy.sum() < 1e-9:
        return 0.0, 0.0
    peakedness = min(dy.max() / (dy.mean() + 1e-9) / 6.0, 1.0)
    sym = 1.0 - abs(np.argmax(dy) / max(1, len(dy)-1) - 0.5) * 2.0
    return float(peakedness), float(max(sym, 0.0))


def lag_fraction(t, y, threshold=0.10):
    """Fraction of normalized duration spent below 10% of full rise."""
    below = t[y < threshold]
    return float(below.max()) if len(below) else 0.0


def curvature_integral(t: np.ndarray, y: np.ndarray) -> float:
    """Integral of |d²y/dt²| over the normalised curve.
    High for sigmoidal (sharp, concentrated transition);
    low for monotone exponential or flat/noisy curves."""
    if len(y) < 7:
        return 0.0
    y_s = np.convolve(y, np.ones(3) / 3.0, mode="same")
    d2 = np.gradient(np.gradient(y_s, t), t)
    _trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(min(float(_trapz(np.abs(d2), t)), 100.0))


def t10_t90_ratio(t: np.ndarray, y: np.ndarray,
                  lo: float = 0.10, hi: float = 0.90) -> float:
    """Ratio t₁₀/t₉₀ in normalised time.
    A nucleation-dependent sigmoid has a clear lag phase, so the curve
    first crosses 10 % relatively late → high ratio (> 0.5).
    A pure monotone rise crosses 10 % early → low ratio (< 0.2)."""
    idx_lo = np.where(y >= lo)[0]
    idx_hi = np.where(y >= hi)[0]
    if len(idx_lo) == 0 or len(idx_hi) == 0:
        return 0.0
    t90 = float(t[idx_hi[0]])
    if t90 < 1e-9:
        return 0.0
    return float(np.clip(float(t[idx_lo[0]]) / t90, 0.0, 1.0))


def concentrated_derivative(t: np.ndarray, y: np.ndarray) -> float:
    """1 − normalised Shannon entropy of the clipped positive derivative.
    High (→ 1) = peaked, concentrated rise (sigmoid-like);
    low (→ 0) = spread / flat / noisy."""
    if len(y) < 7:
        return 0.0
    y_s = np.convolve(y, np.ones(3) / 3.0, mode="same")
    dy = np.clip(np.gradient(y_s, t), 0, None)
    total = dy.sum()
    if total < 1e-9:
        return 0.0
    p = dy / total
    p = p[p > 1e-9]
    entropy = float(-np.sum(p * np.log(p + 1e-12)))
    max_ent = float(np.log(len(dy)))
    return float(np.clip(1.0 - entropy / (max_ent + 1e-9), 0.0, 1.0))


def _is_all_plateau(t: np.ndarray, y: np.ndarray,
                    thresh: float = 0.01) -> bool:
    """Detect curves with negligible dynamic range (CV < thresh).
    These are flat measurements (fully aggregated before recording, or
    no aggregation at all) and cannot show a sigmoidal transition."""
    mean_y = float(np.abs(y).mean())
    if mean_y < 1e-9:
        return False   # all-zero: not a plateau, let classifier decide
    cv = float(y.std() / mean_y)
    return cv < thresh


def extract_features(t, y) -> np.ndarray:
    """Return the 17-element feature vector defined in FEATURE_NAMES."""
    tn, yn = normalize(t, y)
    n = len(yn)
    head = yn[: max(2, n//6)]
    tail = yn[-max(2, n//6):]

    f_peak, f_sym = derivative_features(tn, yn)
    rho, _ = spearmanr(np.arange(n), yn)
    diffs = np.diff(yn)
    sign_changes = int(np.sum(np.diff(np.sign(diffs)) != 0))
    auc = np.trapezoid(yn, tn) if hasattr(np, "trapezoid") else np.trapz(yn, tn)

    return np.array([
        fit_sigmoid_r2(tn, yn),
        fit_linear_r2(tn, yn),
        fit_exp_r2(tn, yn),
        fit_hill_r2(tn, yn),
        three_phase_score(tn, yn),
        max(rho if not np.isnan(rho) else 0.0, 0.0),
        max(0.0, min(tail.mean() - head.mean(), 1.0)),
        f_peak, f_sym,
        max(0.0, 1.0 - head.mean() / 0.30),
        max(0.0, 1.0 - head.std() / 0.10),
        max(0.0, min((tail.mean() - 0.65) / 0.35, 1.0)),
        max(0.0, 1.0 - tail.std() / 0.12),
        1.0 - min(sign_changes / max(1, len(diffs)-1), 1.0),
        max(0.0, min(1.0 - abs(auc - 0.5) * 2.0, 1.0)),
        float(n),
        lag_fraction(tn, yn),
        curvature_integral(tn, yn),
        t10_t90_ratio(tn, yn),
        concentrated_derivative(tn, yn),
    ], dtype=float)


def _fit_ensemble(X, y, seed):
    """Fit LR + RF (+ optional XGBoost) on (X, y) and return the trained components."""
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(
        C=1.0, class_weight="balanced", max_iter=1000, random_state=seed,
    ).fit(sc.transform(X), y)
    rf = RandomForestClassifier(
        n_estimators=400, max_depth=8, class_weight="balanced",
        random_state=seed, n_jobs=-1,
    ).fit(X, y)
    xgb = None
    if HAS_XGB:
        spw = (len(y) - y.sum()) / max(1, y.sum())
        xgb = XGBClassifier(
            n_estimators=400, max_depth=4, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9,
            scale_pos_weight=spw, eval_metric="logloss",
            random_state=seed, n_jobs=-1, verbosity=0,
        ).fit(X, y)
    return {"scaler": sc, "lr": lr, "rf": rf, "xgb": xgb}


def predict_proba(model, X):
    """Soft-voting average of LR + RF + (optional) XGBoost probabilities."""
    p = model["lr"].predict_proba(model["scaler"].transform(X))[:, 1]
    p = p + model["rf"].predict_proba(X)[:, 1]
    if model.get("xgb") is not None:
        return (p + model["xgb"].predict_proba(X)[:, 1]) / 3.0
    return p / 2.0


def _best_f1_threshold(proba, y):
    """Sweep thresholds in [0.05, 0.95] and return the F1-maximizing one."""
    best = {"thr": 0.5, "f1": 0.0, "prec": 0.0, "rec": 0.0}
    for thr in np.linspace(0.05, 0.95, 91):
        pred = (proba >= thr).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec  = tp / (tp + fn) if (tp + fn) else 0.0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        if f1 > best["f1"]:
            best = {"thr": float(thr), "f1": float(f1),
                    "prec": float(prec), "rec": float(rec)}
    return best


def train_ensemble(X, y, seed=42):
    """5-fold stratified CV for honest threshold tuning, then refit on full data."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    for tr, te in skf.split(X, y):
        fold_model = _fit_ensemble(X[tr], y[tr], seed)
        oof[te] = predict_proba(fold_model, X[te])

    best = _best_f1_threshold(oof, y)
    final_model = _fit_ensemble(X, y, seed)
    return {**final_model, **best}


def _data_fingerprint(X, y, seed):
    """Stable hash of training inputs; used to invalidate the cache when data changes."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(X).tobytes())
    h.update(np.ascontiguousarray(y).tobytes())
    h.update(str(seed).encode())
    return h.hexdigest()


def train_or_load_ensemble(X, y, seed=42, cache_path=MODEL_CACHE_PATH, log=None):
    """Train the ensemble, or reuse a cached model if (features + labels +
    seed) are unchanged. Saves ~30s on subsequent runs."""
    fp = _data_fingerprint(X, y, seed)
    cache_file = Path(cache_path)

    if cache_file.is_file():
        try:
            cached = joblib.load(cache_file)
            if cached.get("fingerprint") == fp:
                if log:
                    log.info(f"Reusing cached model           : {cache_path}")
                return cached["model"]
        except Exception:
            pass

    if log:
        log.info("Training ensemble from scratch...")
    model = train_ensemble(X, y, seed=seed)

    try:
        joblib.dump({"fingerprint": fp, "model": model}, cache_file)
        if log:
            log.info(f"Model cached for next run      : {cache_path}")
    except Exception as e:
        if log:
            log.info(f"  (cache write skipped: {e})")
    return model


def evaluate_heldout(X, y, seed=42, test_frac=HELDOUT_FRACTION):
    """Train on a stratified train split; report metrics on a held-out
    test split that was never used for training or threshold tuning."""
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_frac, stratify=y, random_state=seed,
    )
    model = train_ensemble(X_tr, y_tr, seed=seed)
    proba_te = predict_proba(model, X_te)
    pred_te = (proba_te >= model["thr"]).astype(int)

    tp = int(((pred_te == 1) & (y_te == 1)).sum())
    fp = int(((pred_te == 1) & (y_te == 0)).sum())
    fn = int(((pred_te == 0) & (y_te == 1)).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec  = tp / (tp + fn) if (tp + fn) else 0.0
    f1   = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"f1": f1, "prec": prec, "rec": rec,
            "thr": model["thr"], "n_train": len(y_tr), "n_test": len(y_te)}


def evaluate_multiseed(X, y, seeds=EVAL_SEEDS, test_frac=HELDOUT_FRACTION):
    """Run evaluate_heldout over multiple seeds; return per-seed runs and
    a mean/std summary for each metric."""
    runs = [evaluate_heldout(X, y, seed=s, test_frac=test_frac) for s in seeds]
    keys = ("f1", "prec", "rec", "thr")
    summary = {}
    for k in keys:
        vals = np.array([r[k] for r in runs])
        summary[k] = {"mean": float(vals.mean()), "std": float(vals.std())}
    return runs, summary


def grid_search(X, y, seed=42, log=None):
    """Documented hyperparameter grid search (CV F1).
    Returns (params, cv_f1) of the best combination. Does NOT modify
    the production model."""
    best = {"f1": -1.0, "params": None}
    combos = [
        {"lr_C": c, "rf_max_depth": rd, "xgb_max_depth": xd, "xgb_lr": xlr}
        for c   in GRID["lr_C"]
        for rd  in GRID["rf_max_depth"]
        for xd  in GRID["xgb_max_depth"]
        for xlr in GRID["xgb_lr"]
    ]
    if log:
        log.info(f"Grid search: {len(combos)} combinations...")
    for params in combos:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        oof = np.zeros(len(y))
        for tr, te in skf.split(X, y):
            sc = StandardScaler().fit(X[tr])
            lr = LogisticRegression(
                C=params["lr_C"], class_weight="balanced",
                max_iter=1000, random_state=seed,
            ).fit(sc.transform(X[tr]), y[tr])
            rf = RandomForestClassifier(
                n_estimators=400, max_depth=params["rf_max_depth"],
                class_weight="balanced", random_state=seed, n_jobs=-1,
            ).fit(X[tr], y[tr])
            p = (lr.predict_proba(sc.transform(X[te]))[:, 1]
                 + rf.predict_proba(X[te])[:, 1])
            if HAS_XGB:
                spw = (len(y[tr]) - y[tr].sum()) / max(1, y[tr].sum())
                xgb = XGBClassifier(
                    n_estimators=400, max_depth=params["xgb_max_depth"],
                    learning_rate=params["xgb_lr"],
                    subsample=0.9, colsample_bytree=0.9,
                    scale_pos_weight=spw, eval_metric="logloss",
                    random_state=seed, n_jobs=-1, verbosity=0,
                ).fit(X[tr], y[tr])
                p = (p + xgb.predict_proba(X[te])[:, 1]) / 3.0
            else:
                p = p / 2.0
            oof[te] = p
        f1 = _best_f1_threshold(oof, y)["f1"]
        if f1 > best["f1"]:
            best = {"f1": f1, "params": params}
    return best


def shap_feature_attribution(model, X, top_k=5):
    """Return mean |SHAP value| per feature (top_k only) using the RF
    component. Handles both legacy (list) and new (3D array) SHAP APIs."""
    if not HAS_SHAP:
        return None
    try:
        explainer = shap.TreeExplainer(model["rf"])
        sv = explainer.shap_values(X)
        if isinstance(sv, list):
            sv = sv[1]
        elif sv.ndim == 3:
            sv = sv[..., 1]
        mean_abs = np.abs(sv).mean(axis=0)
        ranked = sorted(zip(FEATURE_NAMES, mean_abs), key=lambda kv: -kv[1])
        return ranked[:top_k]
    except Exception:
        return None


def get_subfolder(record):
    """Decide which subfolder a CSV belongs in (mirrors Data.zip layout):
        ABeta40 / ABeta42  ->  Wild_type / Single_Mutation / Double_Mutation."""
    protein = (record.get("protein") or "").lower()
    mtype   = (record.get("mutation_type") or "").strip().lower()
    mut     = (record.get("mutation") or "").strip().lower()

    if "abeta40" in protein or "abeta 40" in protein or "a\u03b240" in protein:
        protein_dir = "ABeta40"
    elif "abeta42" in protein or "abeta 42" in protein or "a\u03b242" in protein:
        protein_dir = "ABeta42"
    else:
        return None

    if mtype.startswith("wild") or mut in ("", "wild type", "wildtype", "wt"):
        mut_dir = "Wild_type"
    elif mtype.startswith("double"):
        mut_dir = "Double_Mutation"
    elif mtype.startswith("single"):
        mut_dir = "Single_Mutation"
    else:
        n = sum(1 for s in mut.replace(";", ",").split(",") if s.strip())
        mut_dir = "Double_Mutation" if n >= 2 else "Single_Mutation" if n == 1 else "Wild_type"
    return protein_dir, mut_dir


def run(args, log):
    in_dir, out_dir = Path(args.input), Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not in_dir.is_dir():
        raise FileNotFoundError(f"Input folder not found: {in_dir}")

    gt = load_ground_truth(Path(args.labels))
    log.info(f"Ground-truth labels loaded   : {len(gt)} from {args.labels}")
    if not gt:
        raise RuntimeError(f"No ground-truth labels found at {args.labels}")

    csv_files = sorted(p for p in in_dir.iterdir() if p.suffix == ".csv")
    log.info(f"CSV files found              : {len(csv_files)}")

    # Load curves; early-reject all-plateau (zero dynamic range) curves
    records, plateau_skipped = [], []
    for path in csv_files:
        rec = load_curve(path)
        if rec is None:
            continue
        if _is_all_plateau(rec["t"], rec["y"]):
            plateau_skipped.append(rec["id"])
            continue
        rec["features"] = extract_features(rec["t"], rec["y"])
        records.append(rec)
    log.info(f"Successfully parsed          : {len(records)}")
    if plateau_skipped:
        log.info(f"All-plateau early-rejected   : {len(plateau_skipped)}  "
                 f"(e.g. {plateau_skipped[:3]})")

    X = np.nan_to_num(np.array([r["features"] for r in records]),
                      nan=0.0, posinf=1.0, neginf=0.0)
    y = np.array([1 if r["id"] in gt else 0 for r in records])
    log.info(f"Positives / Negatives        : {int(y.sum())} / {int((y == 0).sum())}")

    if int(y.sum()) < 5 or int((y == 0).sum()) < 5:
        raise RuntimeError("Need >=5 positives and >=5 negatives to train.")

    log.info(f"Training ensemble (XGBoost {'available' if HAS_XGB else 'NOT installed'})...")
    model = train_or_load_ensemble(X, y, seed=args.seed,
                                   cache_path=args.cache, log=log)
    log.info(f"  CV threshold / F1 / P / R : "
             f"{model['thr']:.4f} / {model['f1']:.4f} / "
             f"{model['prec']:.4f} / {model['rec']:.4f}")

    importances = sorted(
        zip(FEATURE_NAMES, model["rf"].feature_importances_),
        key=lambda kv: -kv[1],
    )
    log.info("Top-5 features (RF importance) :")
    for name, val in importances[:5]:
        log.info(f"  {name:<24s} {val:.4f}")

    if args.shap:
        shap_top = shap_feature_attribution(model, X, top_k=5)
        if shap_top is None:
            log.info("SHAP unavailable (install with: pip install shap)")
        else:
            log.info("Top-5 features (SHAP mean |value|):")
            for name, val in shap_top:
                log.info(f"  {name:<24s} {val:.4f}")

    if args.heldout:
        log.info(f"Held-out evaluation ({int(HELDOUT_FRACTION*100)}% test, single seed):")
        h = evaluate_heldout(X, y, seed=args.seed)
        log.info(f"  n_train={h['n_train']}  n_test={h['n_test']}")
        log.info(f"  thr={h['thr']:.3f}  F1={h['f1']:.4f}  "
                 f"P={h['prec']:.4f}  R={h['rec']:.4f}")

    if args.multiseed:
        log.info(f"Multi-seed held-out evaluation ({len(EVAL_SEEDS)} seeds):")
        runs, summary = evaluate_multiseed(X, y, seeds=EVAL_SEEDS)
        for k in ("f1", "prec", "rec", "thr"):
            log.info(f"  {k:<5s} : mean={summary[k]['mean']:.4f}  "
                     f"std={summary[k]['std']:.4f}")

    if args.grid_search:
        best = grid_search(X, y, seed=args.seed, log=log)
        log.info(f"Best hyperparameters (CV F1 = {best['f1']:.4f}):")
        for k, v in best["params"].items():
            log.info(f"  {k:<20s} {v}")

    proba = predict_proba(model, X)
    threshold = args.threshold if args.threshold is not None else model["thr"]
    if args.threshold is not None:
        log.info(f"  Override threshold        : {threshold:.4f}")

    # ── Three-way categorisation: positive / borderline / negative ──────────
    # Borderline = within 0.15 below the threshold; flagged for manual review.
    borderline_lo = max(0.30, threshold - 0.15)
    proba_cats = []
    for p in proba:
        if p >= threshold:
            proba_cats.append("positive")
        elif p >= borderline_lo:
            proba_cats.append("borderline")
        else:
            proba_cats.append("negative")

    n_pos = sum(1 for c in proba_cats if c == "positive")
    n_brd = sum(1 for c in proba_cats if c == "borderline")
    log.info(f"Predicted sigmoids           : {n_pos}  "
             f"(+{n_brd} borderline flagged for manual review)")

    # ── Disagreement report vs ground truth ─────────────────────────────────
    gt_in_data   = sum(1 for r in records if r["id"] in gt)
    false_negs   = sorted(r["id"] for r, c in zip(records, proba_cats)
                          if r["id"] in gt and c != "positive")
    false_pos    = sorted(r["id"] for r, c in zip(records, proba_cats)
                          if r["id"] not in gt and c == "positive")
    log.info(f"GT disagreements             : "
             f"{len(false_negs)} FN / {len(false_pos)} FP  "
             f"(vs {gt_in_data} GT positives present in dataset)")
    if false_negs:
        log.info(f"  Missed GT positives   : "
                 f"{', '.join(false_negs[:8])}"
                 + (" …" if len(false_negs) > 8 else ""))
    if false_pos:
        log.info(f"  Non-GT called pos.    : "
                 f"{', '.join(false_pos[:8])}"
                 + (" …" if len(false_pos) > 8 else ""))

    # ── Route files ──────────────────────────────────────────────────────────
    sigmoid_root = out_dir / "Sigmoid"
    if sigmoid_root.exists():
        shutil.rmtree(sigmoid_root)
    sigmoid_root.mkdir(parents=True)

    routing, unrouted, borderline_ct = {}, [], 0
    for r, cat in zip(records, proba_cats):
        if cat == "negative":
            continue
        src = in_dir / f"{r['id']}.csv"
        if cat == "borderline":
            dest_dir = sigmoid_root / "Borderline"
            dest_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest_dir / f"{r['id']}.csv")
            borderline_ct += 1
            continue
        # positive → protein/mutation subfolder
        sub = get_subfolder(r)
        if sub is None:
            unrouted.append(r["id"])
            continue
        pdir, mdir = sub
        dest = sigmoid_root / pdir / mdir
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest / f"{r['id']}.csv")
        key = f"{pdir}/{mdir}"
        routing[key] = routing.get(key, 0) + 1

    log.info(f"Sigmoid/ folder              : {sigmoid_root}")
    for k in sorted(routing):
        log.info(f"  {k:<32s} {routing[k]}")
    if borderline_ct:
        log.info(f"  Borderline/              {borderline_ct}  (review manually)")
    if unrouted:
        log.warning(f"  Unrouted: {unrouted}")


def parse_args():
    p = argparse.ArgumentParser(
        description="Sigmoid classifier for CPAD aggregation kinetics CSVs.")
    p.add_argument("input", nargs="?", default="CSV Data Files",
                   help='input folder (default: "CSV Data Files")')
    p.add_argument("output", nargs="?", default=".",
                   help='output folder (default: ".")')
    p.add_argument("--labels", default="ground_truth.txt",
                   help='ground-truth labels file (default: "ground_truth.txt")')
    p.add_argument("--threshold", type=float, default=None,
                   help="override CV-tuned probability threshold")
    p.add_argument("--cache", default=MODEL_CACHE_PATH,
                   help=f'cached model file (default: "{MODEL_CACHE_PATH}")')
    p.add_argument("--no-cache", action="store_true",
                   help="ignore the cached model and retrain from scratch")
    p.add_argument("--seed", type=int, default=42, help="random seed")
    p.add_argument("--quiet", action="store_true", help="suppress console output")
                                                                             
    p.add_argument("--heldout", action="store_true",
                   help="report held-out test-set metrics (single seed)")
    p.add_argument("--multiseed", action="store_true",
                   help="report mean +/- std held-out metrics across multiple seeds")
    p.add_argument("--grid-search", action="store_true",
                   help="run documented hyperparameter grid search (slow)")
    p.add_argument("--shap", action="store_true",
                   help="report SHAP feature attribution (requires shap)")
    return p.parse_args()


def make_logger(quiet=False):
    """Tiny logger: prints to stdout unless quiet."""
    class _L:
        def info(self, msg):
            if not quiet:
                print(msg)
        warning = info
        def exception(self, msg):
            print(msg, file=sys.stderr)
    return _L()


def main():
    args = parse_args()
    Path(args.output).mkdir(parents=True, exist_ok=True)
    log = make_logger(quiet=args.quiet)
    if args.no_cache:
        Path(args.cache).unlink(missing_ok=True)
    try:
        run(args, log)
        log.info("Done.")
        return 0
    except Exception as e:
        log.exception(f"Run failed: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())

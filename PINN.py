"""
PINN.py — Physics-Informed Neural Network for amyloid aggregation kinetics.

Discovers Knowles-Meisl rate constants (k_n, k_p, k_2) from ThT curves.
No pre-specified bias: experimental conditions are model inputs, not corrections.
The concentration-confound diagnostic (Figure 6) reveals whether WT/MUT
differences are concentration-driven or intrinsic.

Usage:
    python PINN.py --data_root Processed_Data
    python PINN.py --mode train   --data_root Processed_Data --epochs 300
    python PINN.py --mode analyze --metadata pinn_runs/metadata.csv
"""
from __future__ import annotations

import argparse, math, warnings
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

try:
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except Exception:
    _HAS_MPL = False

try:
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    _HAS_SK = True
except Exception:
    _HAS_SK = False

try:
    from scipy import stats as _sci
    _HAS_SCI = True
except Exception:
    _HAS_SCI = False

EPS = 1e-9


# ── Config ────────────────────────────────────────────────────────────────────

@dataclass
class Config:
    seed:          int   = 42
    device:        str   = "cuda" if torch.cuda.is_available() else "cpu"

    # Network
    hidden:        int   = 128
    latent_dim:    int   = 16
    emb_dim:       int   = 16
    n_fourier:     int   = 16
    enc_depth:     int   = 3
    field_depth:   int   = 3

    # Physics
    n_c:           float = 2.0
    n_coll:        int   = 16     # extra physics points per batch

    # Training
    epochs:        int   = 200
    batch_size:    int   = 32    # larger → fewer steps/epoch
    lr:            float = 5e-4
    weight_decay:  float = 1e-5
    grad_clip:     float = 0.5
    n_starts:      int   = 1     # increase to 3 for best quality

    # Loss weights
    w_data:        float = 1.0
    w_phys:        float = 0.005
    w_deriv:       float = 0.05
    w_z:           float = 1e-3
    w_r:           float = 1e-2
    w_cls:         float = 0.4

    # Curriculum
    phys_start:    int   = 30
    phys_full:     int   = 120
    cls_start:     int   = 40
    cls_full:      int   = 80

    # Phase loss weights (growth phase most informative)
    pw_lag:        float = 0.6
    pw_growth:     float = 1.8
    pw_plateau:    float = 0.6

    # Early stopping
    patience:      int   = 40
    min_delta:     float = 1e-5

    out_dir:       Path  = Path("pinn_runs")


CFG = Config()


def set_seed(s: int):
    torch.manual_seed(s)
    np.random.seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


# ── Metadata builder ──────────────────────────────────────────────────────────

def build_metadata(data_root: Path, out_csv: Path) -> pd.DataFrame:
    """Scan PhysicsReady folders → flat metadata CSV with dataset-level z-scores."""
    files = sorted(data_root.rglob("PhysicsReady/*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No PhysicsReady CSVs found under {data_root}.\n"
            "Run Pipeline.py first, then: --data_root Processed_Data"
        )

    rows = []
    for f in files:
        parts = f.parts
        try:
            pr             = next(i for i, p in enumerate(parts) if p == "PhysicsReady")
            protein        = parts[pr - 2]
            mutation_group = parts[pr - 1]
        except StopIteration:
            continue
        if "ABeta" not in protein:
            continue

        stem   = f.stem
        is_aug = "_aug" in stem and not stem.endswith("_aug0")
        source = stem.split("_aug")[0] if "_aug" in stem else stem

        try:
            r0 = pd.read_csv(f, nrows=1)
        except Exception:
            continue

        def _g(col, default=float("nan")):
            return float(r0[col].iloc[0]) if col in r0.columns and pd.notna(r0[col].iloc[0]) else default

        rows.append({
            "source_stem":    source,
            "stem":           stem,
            "physics_path":   str(f.resolve()),
            "protein":        protein,
            "mutation_group": mutation_group,
            "class":          "wild_type" if mutation_group == "Wild_type" else "mutated",
            "iso":            0 if "40" in protein else 1,
            "is_augmented":   int(is_aug),
            "m0_uM":          _g("m0_uM"),
            "temperature_C":  _g("temperature_C"),
            "ph":             _g("ph"),
            "has_seeds":      int(_g("has_seeds", 0)),
        })

    df = pd.DataFrame(rows)
    # Dataset-level z-scores — computed from data, never hardcoded
    for col in ["m0_uM", "temperature_C", "ph"]:
        valid = df[col].dropna()
        mu, std = float(valid.mean()), float(valid.std() + EPS)
        df[f"{col}_z"] = (df[col].fillna(mu) - mu) / std

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    print(f"[metadata] {len(df)} curves → {out_csv}")
    print(f"  WT={int((df['class']=='wild_type').sum())}  MUT={int((df['class']=='mutated').sum())}")
    print("\n── Condition audit ───────────────────────────────────────────")
    for prot in sorted(df["protein"].unique()):
        for cls in ["wild_type", "mutated"]:
            g = df[(df["protein"] == prot) & (df["class"] == cls)]
            if not len(g):
                continue
            print(f"  {prot:8s} {cls:10s}  n={len(g):4d}  "
                  f"m0=[{g['m0_uM'].min():.1f}, {g['m0_uM'].max():.1f}] µM  "
                  f"T=[{g['temperature_C'].min():.0f}, {g['temperature_C'].max():.0f}] °C  "
                  f"pH=[{g['ph'].min():.1f}, {g['ph'].max():.1f}]")
    print()
    return df


# ── Dataset ────────────────────────────────────────────────────────────────────

class KineticDataset(Dataset):
    PHASE = {"lag": 0, "growth": 1, "plateau": 2}

    def __init__(self, meta_csv: Path):
        self.df = pd.read_csv(meta_csv).reset_index(drop=True)
        # Mean-impute missing m0 (z-score 0 = mean, flagged via m0_uM_z already)
        for col in ["m0_uM_z", "temperature_C_z", "ph_z"]:
            if col in self.df.columns:
                self.df[col] = self.df[col].fillna(0.0)
            else:
                self.df[col] = 0.0

        muts = sorted(self.df["mutation_group"].fillna("UNKNOWN").unique())
        self.mut_vocab = {m: i for i, m in enumerate(muts)}
        self._cache: list = [None] * len(self.df)

        # Sample a few files to get n_pts
        lens = []
        for i in range(min(5, len(self.df))):
            try:
                lens.append(len(pd.read_csv(self.df.iloc[i]["physics_path"],
                                            usecols=["t_norm"])))
            except Exception:
                pass
        self.n_pts = max(lens) if lens else 120

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        if self._cache[idx] is not None:
            return self._cache[idx]

        row  = self.df.iloc[idx]
        phys = pd.read_csv(row["physics_path"])

        t   = phys["t_norm"].values.astype(np.float32)
        mg  = phys["m_global"].values.astype(np.float32)

        # Per-curve [0, 1] normalisation so physics ODE is dimensionless
        mn, mx = float(mg.min()), float(mg.max())
        rng    = mx - mn + EPS
        m      = (mg - mn) / rng
        dm     = phys["dm_dt"].values.astype(np.float32)   / rng
        d2m    = phys["d2m_dt2"].values.astype(np.float32) / (rng ** 2)
        w      = phys["data_weight"].values.astype(np.float32)

        # Soft phase probabilities → phase weight signal
        pl  = phys["p_lag"].values.astype(np.float32)
        pg  = phys["p_growth"].values.astype(np.float32)
        pp  = phys["p_plateau"].values.astype(np.float32)
        pw  = pl * CFG.pw_lag + pg * CFG.pw_growth + pp * CFG.pw_plateau

        if "phase" in phys.columns:
            phase = np.array([self.PHASE.get(str(p).lower(), 1)
                              for p in phys["phase"].values], dtype=np.int64)
        else:
            phase = np.where(m < 0.15, 0, np.where(m < 0.85, 1, 2)).astype(np.int64)

        # Conditioning: [m0_z, temp_z, ph_z, has_seeds, iso]
        cond = np.array([
            float(row["m0_uM_z"]),
            float(row["temperature_C_z"]),
            float(row["ph_z"]),
            float(row.get("has_seeds", 0)),
            float(row.get("iso", 0)),
        ], dtype=np.float32)

        cls    = 0 if str(row.get("class", "wild_type")) == "wild_type" else 1
        mut_id = self.mut_vocab.get(str(row.get("mutation_group", "UNKNOWN")), 0)

        entry = {
            "t":      torch.from_numpy(t),
            "m":      torch.from_numpy(m),
            "dm":     torch.from_numpy(dm),
            "d2m":    torch.from_numpy(d2m),
            "w":      torch.from_numpy(w * pw),
            "phase":  torch.from_numpy(phase),
            "cond":   torch.from_numpy(cond),
            "m0":     torch.tensor(float(row["m0_uM"]) if pd.notna(row["m0_uM"]) else 0.0,
                                   dtype=torch.float32),
            "iso":    torch.tensor(int(row.get("iso", 0)),   dtype=torch.long),
            "mut_id": torch.tensor(mut_id,                   dtype=torch.long),
            "class":  torch.tensor(cls,                      dtype=torch.long),
            "idx":    torch.tensor(idx,                      dtype=torch.long),
        }
        self._cache[idx] = entry
        return entry


def collate(batch: list) -> dict:
    max_len = max(b["t"].shape[0] for b in batch)

    out = {}
    for k in ["t", "m", "dm", "d2m", "w"]:
        pads = []
        for b in batch:
            x = b[k]
            if x.shape[0] < max_len:
                x = torch.cat([x, x[-1:].expand(max_len - x.shape[0])])
            pads.append(x)
        out[k] = torch.stack(pads)

    pads = []
    for b in batch:
        x = b["phase"]
        if x.shape[0] < max_len:
            x = torch.cat([x, x[-1:].expand(max_len - x.shape[0])])
        pads.append(x)
    out["phase"] = torch.stack(pads)

    for k in ["cond", "m0", "iso", "mut_id", "class", "idx"]:
        out[k] = torch.stack([b[k] for b in batch])
    return out


# ── Network ───────────────────────────────────────────────────────────────────

class FourierEmbed(nn.Module):
    """Learnable Fourier time embedding."""
    def __init__(self, n: int = 16, sigma: float = 6.0):
        super().__init__()
        self.freqs = nn.Parameter(
            torch.exp(torch.linspace(0.0, math.log(sigma), n // 2))
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        if t.dim() == 2:
            t = t.unsqueeze(-1)                          # [B, N, 1]
        x = 2 * math.pi * t * self.freqs.view(1, 1, -1) # [B, N, n//2]
        return torch.cat([torch.sin(x), torch.cos(x)], dim=-1)  # [B, N, n]


class ResBlock(nn.Module):
    def __init__(self, d: int, dropout: float = 0.0):
        super().__init__()
        self.seq = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d, d),
        )
    def forward(self, x): return x + self.seq(x)


class MLP(nn.Module):
    def __init__(self, in_d: int, h: int, out_d: int, depth: int, drop: float = 0.0):
        super().__init__()
        self.proj   = nn.Linear(in_d, h)
        self.blocks = nn.ModuleList([ResBlock(h, drop) for _ in range(depth)])
        self.head   = nn.Linear(h, out_d)

    def forward(self, x):
        h = self.proj(x)
        for b in self.blocks:
            h = b(h)
        return self.head(h)


class Encoder(nn.Module):
    """
    Amortised encoder: (m, dm, d2m, cond) → (k_n, k_p, k_2, z).
    AdaptiveAvgPool1d handles variable sequence lengths.
    Rate constants bounded to physical ranges via sigmoid-exp mapping.
    """
    POOL = 64
    BOUNDS = {"k_n": (1e-8, 1e-1), "k_p": (1e-3, 1e2), "k_2": (1e-8, 1e-1)}

    def __init__(self, cond_dim: int, hidden: int, latent_dim: int, depth: int):
        super().__init__()
        self.pool  = nn.AdaptiveAvgPool1d(self.POOL)
        self.trunk = MLP(self.POOL * 3 + cond_dim, hidden, hidden, depth, drop=0.1)
        self.head_k = nn.Linear(hidden, 3)
        self.head_z = nn.Linear(hidden, latent_dim)

    @staticmethod
    def _bound(raw, lo, hi):
        return torch.exp(math.log(lo) + (math.log(hi) - math.log(lo)) * torch.sigmoid(raw))

    def forward(self, m, dm, d2m, cond):
        mp  = self.pool(m.unsqueeze(1)).squeeze(1)
        dmp = self.pool(dm.unsqueeze(1)).squeeze(1)
        d2p = self.pool(d2m.unsqueeze(1)).squeeze(1)
        h   = self.trunk(torch.cat([mp, dmp, d2p, cond], dim=-1))
        raw = self.head_k(h)
        k_n = self._bound(raw[:, 0], *self.BOUNDS["k_n"])
        k_p = self._bound(raw[:, 1], *self.BOUNDS["k_p"])
        k_2 = self._bound(raw[:, 2], *self.BOUNDS["k_2"])
        z   = self.head_z(h)
        return k_n, k_p, k_2, z


class PhysicsField(nn.Module):
    """Continuous neural field m(t); autograd gives dm/dt."""
    def __init__(self, fourier: FourierEmbed, cond_dim: int, z_dim: int,
                 hidden: int, depth: int):
        super().__init__()
        self.fourier = fourier
        self.net = MLP(2 * fourier.freqs.numel() + cond_dim + z_dim, hidden, 1, depth)

    def forward(self, t, cond, z):
        te = self.fourier(t)
        N  = t.shape[1]
        x  = torch.cat([te,
                        cond.unsqueeze(1).expand(-1, N, -1),
                        z.unsqueeze(1).expand(-1, N, -1)], dim=-1)
        return F.softplus(self.net(x).squeeze(-1))   # [B, N], non-negative


class ResidualGate(nn.Module):
    """
    Gated neural residual absorbing dynamics not captured by the KM ODE.
    Gate is initialised near-zero; grows only when the ODE cannot fit.
    """
    def __init__(self, fourier: FourierEmbed, cond_dim: int, z_dim: int, hidden: int):
        super().__init__()
        self.fourier = fourier
        self.net  = MLP(2 * fourier.freqs.numel() + cond_dim + z_dim, hidden, 1, depth=2)
        self.gate = nn.Sequential(nn.Linear(z_dim, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, t, cond, z):
        te = self.fourier(t)
        N  = t.shape[1]
        x  = torch.cat([te,
                        cond.unsqueeze(1).expand(-1, N, -1),
                        z.unsqueeze(1).expand(-1, N, -1)], dim=-1)
        r    = self.net(x).squeeze(-1)                      # [B, N]
        gate = torch.sigmoid(self.gate(z) - 4.0)            # [B, 1], near-zero
        return r * gate


# ── Knowles-Meisl ODE ─────────────────────────────────────────────────────────

def km_rhs(m, k_n, k_p, k_2, n_c: float = 2.0):
    """Dimensionless KM RHS in [0,1] space: dm/dt = (k_p·m + k_2·m²)·(1−m) + k_n·(1−m)^n_c"""
    free = (1.0 - m).clamp(min=0.0)
    return (k_p * m + k_2 * m * m) * free + k_n * free.pow(n_c)


def rk4(m0: torch.Tensor, t: torch.Tensor,
        k_n, k_p, k_2, res_fn=None, n_c: float = 2.0) -> torch.Tensor:
    """4th-order Runge-Kutta integration of the KM ODE."""
    steps = [m0]
    for i in range(t.shape[1] - 1):
        mi = steps[-1]
        h  = (t[:, i+1] - t[:, i]).clamp(min=1e-6)

        def rhs(t_now, mn):
            r = km_rhs(mn, k_n, k_p, k_2, n_c)
            if res_fn is not None:
                r = r + res_fn(t_now)
            return r

        k1 = rhs(t[:, i],             mi)
        k2 = rhs(t[:, i] + 0.5 * h,  mi + 0.5 * h * k1)
        k3 = rhs(t[:, i] + 0.5 * h,  mi + 0.5 * h * k2)
        k4 = rhs(t[:, i+1],           mi + h * k3)
        steps.append((mi + h * (k1 + 2*k2 + 2*k3 + k4) / 6).clamp(0.0, 1.0))
    return torch.stack(steps, dim=1)


# ── PINN model ────────────────────────────────────────────────────────────────

class PINN(nn.Module):

    def __init__(self, n_mutations: int, cfg: Config = CFG):
        super().__init__()
        self.cfg   = cfg
        cond_dim   = cfg.emb_dim * 2       # cond_proj + mut_emb concatenated

        self.cond_proj = nn.Sequential(
            nn.Linear(5, cfg.emb_dim), nn.LayerNorm(cfg.emb_dim), nn.GELU()
        )
        self.mut_emb   = nn.Embedding(n_mutations, cfg.emb_dim)
        self.fourier   = FourierEmbed(cfg.n_fourier)
        self.encoder   = Encoder(cond_dim, cfg.hidden, cfg.latent_dim, cfg.enc_depth)
        self.field     = PhysicsField(self.fourier, cond_dim, cfg.latent_dim,
                                      cfg.hidden, cfg.field_depth)
        self.residual  = ResidualGate(self.fourier, cond_dim, cfg.latent_dim, cfg.hidden)

        # Classifier: log(k_n, k_p, k_2) + z + iso → binary WT/MUT
        cls_in = 3 + cfg.latent_dim + 1
        self.classifier = nn.Sequential(
            nn.Linear(cls_in, cfg.hidden), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(cfg.hidden, cfg.hidden // 2), nn.GELU(),
            nn.Linear(cfg.hidden // 2, 2),
        )

    def _embed_cond(self, cond, mut_id):
        return torch.cat([self.cond_proj(cond), self.mut_emb(mut_id)], dim=-1)

    def forward(self, batch: dict, coll_t: Optional[torch.Tensor] = None) -> dict:
        t, m, dm, d2m = batch["t"], batch["m"], batch["dm"], batch["d2m"]
        cond_raw, mut_id, iso = batch["cond"], batch["mut_id"], batch["iso"]

        cond           = self._embed_cond(cond_raw, mut_id)          # [B, cond_dim]
        k_n, k_p, k_2, z = self.encoder(m, dm, d2m, cond)           # [B] each

        # Neural field — plain forward, no create_graph (11x faster than autograd)
        m_f    = self.field(t, cond, z)                              # [B, N]

        # Finite-difference dm/dt — exact gradients w.r.t. field params, no autograd overhead
        dt     = (t[:, 1:] - t[:, :-1]).clamp(min=1e-6)             # [B, N-1]
        dm_f   = (m_f[:, 1:] - m_f[:, :-1]) / dt                   # [B, N-1]
        m_mid  = 0.5 * (m_f[:, 1:] + m_f[:, :-1])                  # [B, N-1] midpoints

        # KM residual at midpoints
        kn_b, kp_b, k2_b = k_n[:, None], k_p[:, None], k_2[:, None]
        t_mid    = 0.5 * (t[:, 1:] + t[:, :-1])                     # [B, N-1]
        R_obs    = self.residual(t,     cond, z)                     # [B, N]
        R_mid    = 0.5 * (R_obs[:, 1:] + R_obs[:, :-1])             # [B, N-1]
        rhs_full = km_rhs(m_mid, kn_b, kp_b, k2_b, self.cfg.n_c) + R_mid  # [B, N-1]

        # Collocation: sample extra time points, FD physics loss there too
        coll_pkg = None
        if coll_t is not None and coll_t.shape[1] >= 2:
            # sort collocation times so FD makes sense
            coll_t_s, _ = torch.sort(coll_t, dim=1)
            m_c    = self.field(coll_t_s, cond, z)
            dt_c   = (coll_t_s[:, 1:] - coll_t_s[:, :-1]).clamp(min=1e-6)
            dm_c   = (m_c[:, 1:] - m_c[:, :-1]) / dt_c
            m_c_m  = 0.5 * (m_c[:, 1:] + m_c[:, :-1])
            R_c    = self.residual(coll_t_s, cond, z)
            R_c_m  = 0.5 * (R_c[:, 1:] + R_c[:, :-1])
            rhs_c  = km_rhs(m_c_m, kn_b, kp_b, k2_b, self.cfg.n_c) + R_c_m
            coll_pkg = {"dm": dm_c, "rhs": rhs_c}

        # RK4 trajectory — pure KM ODE (residual stays in physics loss only)
        m_traj = rk4(m_f[:, 0].detach(), t, k_n, k_p, k_2, n_c=self.cfg.n_c)

        feats  = torch.cat([
            torch.log10(k_n + 1e-30)[:, None],
            torch.log10(k_p + 1e-30)[:, None],
            torch.log10(k_2 + 1e-30)[:, None],
            z,
            iso.float()[:, None],
        ], dim=-1)
        logits = self.classifier(feats)

        return dict(m_field=m_f, m_traj=m_traj, dm_field=dm_f,
                    rhs_full=rhs_full, R=R_obs,
                    k_n=k_n, k_p=k_p, k_2=k_2, z=z,
                    logits=logits, coll=coll_pkg)


# ── Loss ──────────────────────────────────────────────────────────────────────

def _ramp(ep, start, full):
    if ep < start:  return 0.0
    if ep >= full:  return 1.0
    return (ep - start) / max(1, full - start)


def compute_loss(out, batch, cfg, epoch) -> Tuple[torch.Tensor, dict]:
    m, dm    = batch["m"], batch["dm"]
    w        = batch["w"].clamp(min=1e-6)
    w        = w / w.sum(-1, keepdim=True).clamp(min=EPS)
    w_mid    = 0.5 * (w[:, 1:] + w[:, :-1])   # weights at N-1 midpoints

    L_data  = (w * (0.5 * (out["m_field"] - m).pow(2)
                  + 0.5 * (out["m_traj"]  - m).pow(2))).mean()
    L_phys  = (w_mid * (out["dm_field"] - out["rhs_full"]).pow(2)).mean()
    if out["coll"] is not None:
        L_phys = L_phys + (out["coll"]["dm"] - out["coll"]["rhs"]).pow(2).mean()
    L_deriv = (w_mid * (out["dm_field"] - dm[:, :-1]).pow(2)).mean()
    L_cls   = F.cross_entropy(out["logits"], batch["class"])
    L_z     = out["z"].pow(2).mean()
    L_r     = out["R"].pow(2).mean()

    a_p = _ramp(epoch, cfg.phys_start, cfg.phys_full)
    a_c = _ramp(epoch, cfg.cls_start,  cfg.cls_full)

    total = (cfg.w_data * L_data
             + a_p * cfg.w_phys  * L_phys
             + a_p * cfg.w_deriv * L_deriv
             + a_c * cfg.w_cls   * L_cls
             + cfg.w_z * L_z
             + cfg.w_r * L_r)

    return total, {"total": float(total), "data": float(L_data),
                   "phys": float(L_phys), "deriv": float(L_deriv),
                   "cls":  float(L_cls),  "a_p": a_p, "a_c": a_c}


# ── Data split ────────────────────────────────────────────────────────────────

def source_split(ds, val_frac=0.2, seed=42):
    src = ds.df["source_stem"].unique()
    rng = np.random.default_rng(seed)
    src = rng.permutation(src)
    val = set(src[:max(1, int(len(src) * val_frac))])
    tr  = ds.df.index[~ds.df["source_stem"].isin(val)].tolist()
    va  = ds.df.index[ ds.df["source_stem"].isin(val)].tolist()
    return Subset(ds, tr), Subset(ds, va)


def _coll_sample(t, n):
    """70% growth-phase, 30% uniform collocation points."""
    t_min = t.min(1, keepdim=True).values
    t_max = t.max(1, keepdim=True).values
    t_lag = t_min + 0.15 * (t_max - t_min)
    t_g2  = (t_lag + 0.7 * (t_max - t_lag)).clamp(max=t_max)
    ng, nu = int(n * 0.7), n - int(n * 0.7)
    return torch.cat([
        torch.rand(t.shape[0], nu, device=t.device) * (t_max - t_min) + t_min,
        torch.rand(t.shape[0], ng, device=t.device) * (t_g2  - t_lag) + t_lag,
    ], dim=1)


# ── Training ──────────────────────────────────────────────────────────────────

def _train_one(ds, cfg, start=0):
    set_seed(cfg.seed + start * 1000)
    tr_ds, va_ds = source_split(ds, 0.2, cfg.seed + start)
    tr_ld = DataLoader(tr_ds, cfg.batch_size, shuffle=True,  collate_fn=collate, drop_last=True)
    va_ld = DataLoader(va_ds, cfg.batch_size, shuffle=False, collate_fn=collate)

    model = PINN(len(ds.mut_vocab), cfg).to(cfg.device)
    opt   = torch.optim.AdamW(model.parameters(), cfg.lr, weight_decay=cfg.weight_decay)
    sch   = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.epochs)
    best_val, no_imp, best_state, logs = math.inf, 0, None, []

    for ep in range(1, cfg.epochs + 1):
        model.train()
        tr_a, n = {}, 0
        for b in tr_ld:
            b   = {k: v.to(cfg.device) for k, v in b.items()}
            opt.zero_grad()
            out = model(b, _coll_sample(b["t"], cfg.n_coll))
            L, p = compute_loss(out, b, cfg, ep)
            if not torch.isfinite(L) or L > 1e6:
                opt.zero_grad(); continue
            L.backward()
            if not all(torch.isfinite(p2.grad).all()
                       for p2 in model.parameters() if p2.grad is not None):
                opt.zero_grad(); continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            sz = b["t"].size(0)
            for k, v in p.items(): tr_a[k] = tr_a.get(k, 0.0) + v * sz
            n += sz
        for k in tr_a: tr_a[k] /= max(1, n)

        model.eval()
        va_a, nv, correct, total = {}, 0, 0, 0
        for b in va_ld:
            b = {k: v.to(cfg.device) for k, v in b.items()}
            with torch.enable_grad():
                out = model(b, _coll_sample(b["t"], cfg.n_coll))
            with torch.no_grad():
                L, p = compute_loss(out, b, cfg, ep)
                sz   = b["t"].size(0)
                for k, v in p.items(): va_a[k] = va_a.get(k, 0.0) + v * sz
                nv      += sz
                correct += (out["logits"].argmax(-1) == b["class"]).sum().item()
                total   += sz
        for k in va_a: va_a[k] /= max(1, nv)
        acc = correct / max(1, total)
        sch.step()

        print(f"[{start+1}] ep {ep:3d}  tr={tr_a['total']:.4f} "
              f"data={tr_a['data']:.4f} phys={tr_a['phys']:.4f} "
              f"val={va_a['total']:.4f} acc={acc:.3f} a_p={tr_a['a_p']:.2f}")
        logs.append({"start": start, "epoch": ep,
                     **{f"tr_{k}": v for k, v in tr_a.items()},
                     **{f"va_{k}": v for k, v in va_a.items()},
                     "val_acc": acc})

        vl = va_a["total"]
        if math.isfinite(vl) and vl < best_val - cfg.min_delta:
            best_val, no_imp = vl, 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        elif math.isfinite(vl):
            no_imp += 1
            if no_imp >= cfg.patience:
                print(f"  Early stop at epoch {ep}"); break

    if best_state:
        model.load_state_dict({k: v.to(cfg.device) for k, v in best_state.items()})
    return model, best_val, logs


def train(meta_csv: Path, cfg: Config = CFG):
    set_seed(cfg.seed)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    ds = KineticDataset(meta_csv)
    best_model, best_loss, all_logs = None, math.inf, []

    for s in range(cfg.n_starts):
        print(f"\n{'='*60}\nMULTI-START {s+1}/{cfg.n_starts}\n{'='*60}")
        model, loss, logs = _train_one(ds, cfg, s)
        all_logs.extend(logs)
        if loss < best_loss:
            best_loss, best_model = loss, model
            torch.save({
                "state": model.state_dict(),
                "mut_vocab": ds.mut_vocab,
                "config": asdict(cfg) | {"out_dir": str(cfg.out_dir)},
                "val_loss": loss,
            }, cfg.out_dir / "best.pt")
            print(f"  ✓ best saved  val_loss={loss:.5f}")

    pd.DataFrame(all_logs).to_csv(cfg.out_dir / "training_log.csv", index=False)
    print(f"\n[train] best val_loss={best_loss:.5f} → {cfg.out_dir / 'best.pt'}")
    return best_model, ds


# ── Feature extraction ────────────────────────────────────────────────────────

def extract(meta_csv: Path, ckpt: Path, cfg: Config = CFG) -> pd.DataFrame:
    ck    = torch.load(ckpt, map_location=cfg.device, weights_only=False)
    ds    = KineticDataset(meta_csv)
    ds.mut_vocab = ck["mut_vocab"]
    model = PINN(len(ck["mut_vocab"]), cfg).to(cfg.device)
    model.load_state_dict(ck["state"]); model.eval()

    loader = DataLoader(ds, 32, shuffle=False, collate_fn=collate)
    rows   = []
    for batch in loader:
        bdev = {k: v.to(cfg.device) for k, v in batch.items()}
        with torch.enable_grad():
            out = model(bdev)
        k_n  = out["k_n"].detach().cpu().numpy()
        k_p  = out["k_p"].detach().cpu().numpy()
        k_2  = out["k_2"].detach().cpu().numpy()
        z    = out["z"].detach().cpu().numpy()
        R    = out["R"].detach().cpu().numpy()
        mt   = out["m_traj"].detach().cpu().numpy()
        m_tr = batch["m"].numpy(); t_ar = batch["t"].numpy()

        for i, idx in enumerate(batch["idx"].numpy()):
            row = ds.df.iloc[int(idx)]
            ti, mi = t_ar[i], m_tr[i]
            entry = {
                "source_stem":  row["source_stem"],
                "stem":         row["stem"],
                "protein":      row["protein"],
                "class":        row["class"],
                "mutation_group": row["mutation_group"],
                "iso":          int(row.get("iso", 0)),
                "is_augmented": int(row.get("is_augmented", 0)),
                "m0_uM":        float(row["m0_uM"]) if pd.notna(row["m0_uM"]) else float("nan"),
                "temperature_C": float(row["temperature_C"]),
                "ph":            float(row["ph"]),
                "k_n":           float(k_n[i]),
                "k_p":           float(k_p[i]),
                "k_2":           float(k_2[i]),
                "log10_k_n":     float(np.log10(k_n[i] + 1e-30)),
                "log10_k_p":     float(np.log10(k_p[i] + 1e-30)),
                "log10_k_2":     float(np.log10(k_2[i] + 1e-30)),
                "lag_time":      float(ti[np.argmin(np.abs(mi - 0.10))]),
                "t_half":        float(ti[np.argmin(np.abs(mi - 0.50))]),
                "max_slope":     float(np.max(np.gradient(mi, ti + 1e-9))),
                "fit_rms":       float(np.sqrt(np.mean((mt[i] - mi) ** 2))),
                "residual_mag":  float(np.mean(np.abs(R[i]))),
            }
            for j, zj in enumerate(z[i]):
                entry[f"z_{j}"] = float(zj)
            rows.append(entry)

    df = pd.DataFrame(rows)
    df.to_csv(cfg.out_dir / "features.csv", index=False)
    print(f"[extract] {len(df)} rows → {cfg.out_dir / 'features.csv'}")
    return df


# ── Biomarker statistics ──────────────────────────────────────────────────────

def _welch(a, b):
    if _HAS_SCI:
        t, p = _sci.ttest_ind(a, b, equal_var=False, nan_policy="omit")
        return float(t), float(p)
    a, b  = np.asarray(a, float), np.asarray(b, float)
    se    = math.sqrt(a.var(ddof=1)/len(a) + b.var(ddof=1)/len(b) + EPS)
    tstat = (a.mean() - b.mean()) / se
    return float(tstat), float(min(1.0, 2*(1 - 0.5*(1 + math.erf(abs(tstat)/math.sqrt(2))))))


def _cliffs(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(((a[:, None] > b[None, :]).sum() - (a[:, None] < b[None, :]).sum())
                 / (len(a) * len(b) + EPS))


def _bh(pvals):
    p = np.asarray(pvals); n = len(p); o = np.argsort(p)
    adj = np.minimum.accumulate((p[o] * n / np.arange(1, n+1))[::-1])[::-1]
    out = np.empty_like(adj); out[o] = np.clip(adj, 0, 1)
    return out


def analyze(feat_csv: Path, cfg: Config = CFG) -> dict:
    raw = pd.read_csv(feat_csv)
    # Collapse augmented variants → source-level means
    num = [c for c in raw.columns if c not in
           {"source_stem","stem","protein","class","mutation_group","iso","is_augmented"}]
    df  = raw.groupby(["source_stem","protein","class","mutation_group","iso"],
                      as_index=False)[num].mean()

    feat_cols = (["log10_k_n","log10_k_p","log10_k_2",
                  "lag_time","t_half","max_slope","fit_rms","residual_mag"]
                 + [c for c in df.columns if c.startswith("z_")])

    results = {}
    for prot in sorted(df["protein"].unique()):
        sub = df[df["protein"] == prot]
        wt  = sub[sub["class"] == "wild_type"]
        mu  = sub[sub["class"] != "wild_type"]
        if len(wt) < 3 or len(mu) < 3:
            print(f"[analyze] {prot}: n_wt={len(wt)} n_mut={len(mu)} — skip (<3).")
            continue

        rows = []
        for c in feat_cols:
            if c not in sub.columns: continue
            a, b = wt[c].dropna().values, mu[c].dropna().values
            if len(a) < 3 or len(b) < 3: continue
            t, p = _welch(a, b)
            d    = _cliffs(b, a)
            rows.append({"feature": c, "t_stat": round(t, 4), "p_raw": round(p, 6),
                         "cliffs_d": round(d, 4),
                         "wt_mean":  round(a.mean(), 4), "wt_std":  round(a.std(), 4),
                         "mut_mean": round(b.mean(), 4), "mut_std": round(b.std(), 4),
                         "n_wt": len(a), "n_mut": len(b)})

        stats = pd.DataFrame(rows)
        if len(stats):
            stats["q_fdr"] = _bh(stats["p_raw"].values).round(6)
            stats["abs_d"] = stats["cliffs_d"].abs()
            stats = stats.sort_values("abs_d", ascending=False).reset_index(drop=True)
            stats.to_csv(cfg.out_dir / f"stats_{prot}.csv", index=False)

        print(f"\n[analyze] {prot}  n_wt={len(wt)}  n_mut={len(mu)}")
        if len(stats):
            print(stats[["feature","wt_mean","mut_mean","cliffs_d","p_raw","q_fdr"]]
                  .head(8).to_string(index=False))

        results[prot] = {"df": sub, "stats": stats, "feats": feat_cols}
    return results


# ── Publishing-level plots ────────────────────────────────────────────────────

_WT   = "#2E86AB"
_MUT  = "#E84855"
_PLAB = {"ABeta40": "Aβ40", "ABeta42": "Aβ42"}


def _pub_style():
    plt.rcParams.update({
        "font.family":        "DejaVu Sans",
        "font.size":          9,
        "axes.linewidth":     0.8,
        "axes.spines.top":    False,
        "axes.spines.right":  False,
        "xtick.major.width":  0.8,
        "ytick.major.width":  0.8,
        "legend.frameon":     False,
        "legend.fontsize":    8,
        "figure.dpi":         150,
        "savefig.dpi":        300,
        "savefig.bbox":       "tight",
        "pdf.fonttype":       42,
        "ps.fonttype":        42,
    })


def _star(q):
    return "***" if q < 0.001 else ("**" if q < 0.01 else ("*" if q < 0.05 else "ns"))


def plot_all(feat_csv: Path, results: dict, meta_csv: Path,
             ckpt: Path, cfg: Config = CFG):
    if not _HAS_MPL:
        print("[plots] matplotlib not available."); return

    _pub_style()
    pd_dir = cfg.out_dir / "plots"
    pd_dir.mkdir(exist_ok=True)

    df_raw = pd.read_csv(feat_csv)
    num    = [c for c in df_raw.columns if c not in
              {"source_stem","stem","protein","class","mutation_group","iso","is_augmented"}]
    df_src = df_raw.groupby(["source_stem","protein","class","mutation_group","iso"],
                             as_index=False)[num].mean()

    # ── Fig 1: Example curve fits ─────────────────────────────────────────────
    ck    = torch.load(ckpt, map_location="cpu", weights_only=False)
    ds    = KineticDataset(meta_csv)
    ds.mut_vocab = ck["mut_vocab"]
    model = PINN(len(ck["mut_vocab"]), cfg)
    model.load_state_dict(ck["state"]); model.eval()

    rng    = np.random.default_rng(42)
    sample = []
    for cls in ["wild_type", "mutated"]:
        idxs = ds.df[ds.df["class"] == cls].index.tolist()
        if idxs:
            sample.extend(rng.choice(idxs, min(3, len(idxs)), replace=False).tolist())
    sample = sample[:6]

    fig, axes = plt.subplots(2, 3, figsize=(10, 6))
    ph_colors = {0: "#ADB5BD", 1: "#2E86AB", 2: "#6C757D"}
    for ai, sidx in enumerate(sample):
        ax   = axes[ai // 3, ai % 3]
        item = ds[sidx]
        with torch.no_grad():
            out = model(collate([item]))
        t  = item["t"].numpy()
        m  = item["m"].numpy()
        ph = item["phase"].numpy()
        mf = out["m_field"].squeeze().numpy()
        mt = out["m_traj"].squeeze().numpy()

        for pid, col in ph_colors.items():
            mask = ph == pid
            if mask.any():
                ax.scatter(t[mask], m[mask], s=7, c=col, alpha=0.75, zorder=2,
                           linewidths=0, label=["Lag","Growth","Plateau"][pid] if ai == 0 else "")
        ax.plot(t, mf, "-",  lw=1.5, color=_MUT,     label="Field"  if ai == 0 else "", zorder=3)
        ax.plot(t, mt, "--", lw=1.2, color="#F4A261", label="RK4"    if ai == 0 else "", zorder=3)

        row = ds.df.iloc[sidx]
        plab = _PLAB.get(row["protein"], row["protein"])
        clab = "WT" if row["class"] == "wild_type" else "MUT"
        ax.set_title(f"{plab} {clab}  m₀={row['m0_uM']:.0f}µM", fontsize=8)
        ax.set_xlabel("t (norm.)", fontsize=8)
        ax.set_ylabel("m (norm.)", fontsize=8)

    axes[0, 0].legend(fontsize=7, handlelength=1.2, ncol=2)
    fig.suptitle("Example curve fits — measured (dots, coloured by phase) vs predicted (lines)",
                 fontsize=9, fontweight="bold")
    fig.tight_layout()
    fig.savefig(pd_dir / "01_curve_fits.png"); plt.close(fig)

    # ── Fig 2: Rate constant violin plots ─────────────────────────────────────
    k_feats = [("log10_k_n", "log₁₀ $k_n$  [nucleation]"),
               ("log10_k_p", "log₁₀ $k_+$  [elongation]"),
               ("log10_k_2", "log₁₀ $k_2$  [secondary]")]
    prots   = [p for p in ["ABeta40","ABeta42"] if p in df_src["protein"].unique()]
    fig, axes = plt.subplots(len(prots), 3, figsize=(11, 4 * len(prots)))
    if len(prots) == 1: axes = axes[None, :]

    for ri, prot in enumerate(prots):
        sub = df_src[df_src["protein"] == prot]
        for ci, (feat, ylabel) in enumerate(k_feats):
            ax  = axes[ri, ci]
            wt  = sub[sub["class"] == "wild_type"][feat].dropna().values
            mu  = sub[sub["class"] != "wild_type"][feat].dropna().values
            if len(wt) == 0 or len(mu) == 0: ax.set_visible(False); continue

            parts = ax.violinplot([wt, mu], [1, 2], showmedians=True, showextrema=False)
            for pc, col in zip(parts["bodies"], [_WT, _MUT]):
                pc.set_facecolor(col); pc.set_alpha(0.65)
            parts["cmedians"].set_color("black"); parts["cmedians"].set_linewidth(1.5)

            for xi, vals in zip([1, 2], [wt, mu]):
                jit = np.random.default_rng(xi + ri * 10).uniform(-0.07, 0.07, len(vals))
                ax.scatter(xi + jit, vals, s=14, c="black", alpha=0.45, zorder=3)

            if results.get(prot) is not None:
                st = results[prot]["stats"]
                rs = st[st["feature"] == feat]
                if len(rs):
                    star   = _star(float(rs["q_fdr"].iloc[0]))
                    y_top  = max(np.nanmax(wt), np.nanmax(mu))
                    y_line = y_top + 0.08 * abs(y_top)
                    ax.plot([1, 2], [y_line, y_line], "-", color="black", lw=0.8)
                    ax.text(1.5, y_line + 0.01 * abs(y_top), star,
                            ha="center", va="bottom", fontsize=10)

            ax.set_xticks([1, 2]); ax.set_xticklabels(["WT", "MUT"], fontsize=9)
            ax.set_ylabel(ylabel, fontsize=8)
            ax.set_title(f"{_PLAB.get(prot, prot)}", fontsize=9, fontweight="bold")

    fig.suptitle("Kinetic rate constants: Wild-type vs Mutant\n"
                 "(*p<0.05  **p<0.01  ***p<0.001, BH-FDR corrected)",
                 fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(pd_dir / "02_rate_constants.png"); plt.close(fig)

    # ── Fig 3: Cliff's delta effect sizes ─────────────────────────────────────
    prots_res = [p for p in ["ABeta40","ABeta42"] if p in results]
    if prots_res:
        fig, axes2 = plt.subplots(1, len(prots_res), figsize=(6 * len(prots_res), 6))
        if len(prots_res) == 1: axes2 = [axes2]
        for ax, prot in zip(axes2, prots_res):
            stats = results[prot]["stats"].head(10)
            cols  = [_MUT if d > 0 else _WT for d in stats["cliffs_d"]]
            ypos  = range(len(stats))
            ax.barh(list(ypos), stats["cliffs_d"].values, color=cols, alpha=0.8, height=0.6)
            ax.axvline(0, color="black", lw=0.8, ls="--")
            ax.set_yticks(list(ypos))
            ax.set_yticklabels(
                [f.replace("log10_","log₁₀ ").replace("_"," ") for f in stats["feature"]],
                fontsize=8)
            ax.set_xlabel("Cliff's δ   (MUT − WT)", fontsize=9)
            ax.set_xlim(-1.1, 1.1)
            ax.set_title(f"{_PLAB.get(prot, prot)} — Effect sizes",
                         fontsize=10, fontweight="bold")
            for j, (_, sr) in enumerate(stats.iterrows()):
                x  = float(sr["cliffs_d"])
                ax.text(x + 0.03 * np.sign(x + EPS), j,
                        _star(float(sr["q_fdr"])),
                        va="center", ha="left" if x >= 0 else "right", fontsize=9)
        fig.tight_layout()
        fig.savefig(pd_dir / "03_effect_sizes.png"); plt.close(fig)

    # ── Fig 4: PCA of latent codes — class and concentration ──────────────────
    if _HAS_SK:
        z_cols = [c for c in df_src.columns if c.startswith("z_")]
        if len(z_cols) >= 2:
            Z   = StandardScaler().fit_transform(df_src[z_cols].values)
            Zp  = PCA(n_components=2, random_state=42).fit(Z)
            var = Zp.explained_variance_ratio_ * 100
            Zp  = Zp.transform(Z)

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))
            for cls, col, lab in [("wild_type", _WT, "WT"), ("mutated", _MUT, "MUT")]:
                m  = df_src["class"] == cls
                ax1.scatter(Zp[m, 0], Zp[m, 1], c=col, s=22, alpha=0.7, label=lab, linewidths=0)
            ax1.set_xlabel(f"PC1 ({var[0]:.1f}%)", fontsize=9)
            ax1.set_ylabel(f"PC2 ({var[1]:.1f}%)", fontsize=9)
            ax1.set_title("Latent codes — coloured by class", fontsize=9, fontweight="bold")
            ax1.legend()

            m0v = df_src["m0_uM"].fillna(df_src["m0_uM"].median()).values
            sc  = ax2.scatter(Zp[:, 0], Zp[:, 1], c=m0v, cmap="plasma",
                              s=22, alpha=0.7, linewidths=0)
            plt.colorbar(sc, ax=ax2, label="m₀ (µM)", shrink=0.8)
            ax2.set_xlabel(f"PC1 ({var[0]:.1f}%)", fontsize=9)
            ax2.set_ylabel(f"PC2 ({var[1]:.1f}%)", fontsize=9)
            ax2.set_title("Latent codes — coloured by concentration", fontsize=9, fontweight="bold")

            fig.suptitle("PCA of neural latent codes\n"
                         "If class separation ≈ concentration separation → concentration confound",
                         fontsize=9, fontweight="bold")
            fig.tight_layout()
            fig.savefig(pd_dir / "04_pca_latent.png"); plt.close(fig)

    # ── Fig 5: Kinetic feature correlation heatmap ────────────────────────────
    hf = [f for f in ["log10_k_n","log10_k_p","log10_k_2",
                       "lag_time","t_half","max_slope","fit_rms"] if f in df_src.columns]
    if len(hf) >= 3:
        corr = df_src[hf].corr()
        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="RdBu_r", aspect="auto")
        plt.colorbar(im, ax=ax, label="Pearson r", shrink=0.8)
        labels = [f.replace("log10_","log₁₀ ").replace("_"," ") for f in hf]
        ax.set_xticks(range(len(hf))); ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(hf))); ax.set_yticklabels(labels, fontsize=8)
        for i in range(len(hf)):
            for j in range(len(hf)):
                v = corr.values[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        fontsize=7, color="white" if abs(v) > 0.5 else "black")
        ax.set_title("Kinetic feature correlations", fontsize=10, fontweight="bold")
        fig.tight_layout()
        fig.savefig(pd_dir / "05_correlation.png"); plt.close(fig)

    # ── Fig 6: Concentration-confound diagnostic ──────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    for ax, feat, ylabel in zip(axes,
            ["log10_k_n", "log10_k_p", "log10_k_2"],
            ["log₁₀ $k_n$", "log₁₀ $k_+$", "log₁₀ $k_2$"]):
        if feat not in df_src.columns: continue
        for cls, col, lab in [("wild_type", _WT, "WT"), ("mutated", _MUT, "MUT")]:
            sub = df_src[df_src["class"] == cls].dropna(subset=["m0_uM", feat])
            if len(sub): ax.scatter(sub["m0_uM"], sub[feat], c=col, s=22, alpha=0.7,
                                    label=lab, linewidths=0)
        ax.set_xlabel("m₀ (µM)", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.legend()
    fig.suptitle("Rate constants vs initial concentration — confound diagnostic\n"
                 "Parallel WT/MUT trends → biology-driven; merged → concentration-driven",
                 fontsize=9, fontweight="bold")
    fig.tight_layout()
    fig.savefig(pd_dir / "06_confound_diagnostic.png"); plt.close(fig)

    print(f"[plots] 6 figures → {pd_dir}/")


# ── CLI ───────────────────────────────────────────────────────────────────────

def _args():
    p = argparse.ArgumentParser(description="Amyloid aggregation PINN")
    p.add_argument("--mode",      choices=["all","train","extract","analyze","metadata"],
                   default="all")
    p.add_argument("--data_root", type=Path, default=None,
                   help="Folder containing ABeta40/ and ABeta42/ sub-folders")
    p.add_argument("--metadata",  type=Path, default=None,
                   help="Pre-built metadata CSV (skips scanning)")
    p.add_argument("--out_dir",   type=Path, default=Path("pinn_runs"))
    p.add_argument("--epochs",    type=int,   default=CFG.epochs)
    p.add_argument("--batch",     type=int,   default=CFG.batch_size)
    p.add_argument("--lr",        type=float, default=CFG.lr)
    p.add_argument("--n_starts",  type=int,   default=CFG.n_starts)
    p.add_argument("--seed",      type=int,   default=CFG.seed)
    return p.parse_args()


def main():
    args           = _args()
    CFG.out_dir    = args.out_dir
    CFG.epochs     = args.epochs
    CFG.batch_size = args.batch
    CFG.lr         = args.lr
    CFG.n_starts   = args.n_starts
    CFG.seed       = args.seed
    CFG.out_dir.mkdir(parents=True, exist_ok=True)

    if args.metadata is not None:
        meta_csv = args.metadata
    elif args.data_root is not None:
        meta_csv = CFG.out_dir / "metadata.csv"
        build_metadata(args.data_root, meta_csv)
    else:
        default = Path("Processed_Data")
        meta_csv = CFG.out_dir / "metadata.csv"
        if default.exists():
            build_metadata(default, meta_csv)
        else:
            print("[ERROR] Provide --data_root Processed_Data  or  --metadata path/to/metadata.csv")
            return

    if args.mode == "metadata":
        return

    ckpt = CFG.out_dir / "best.pt"

    if args.mode in ("all", "train"):
        train(meta_csv, CFG)

    if args.mode in ("all", "extract", "analyze"):
        feats   = extract(meta_csv, ckpt, CFG)
        results = analyze(CFG.out_dir / "features.csv", CFG)
        plot_all(CFG.out_dir / "features.csv", results, meta_csv, ckpt, CFG)
        print(f"\n[done] all outputs → {CFG.out_dir}/")


if __name__ == "__main__":
    main()

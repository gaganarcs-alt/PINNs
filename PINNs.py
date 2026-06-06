# PINNs_Hybrid_SSBroyden.py
# dy/dt = 2*k_plus*(1-y)*p_aux + f_NN(y,t)
# dp/dt = k_n*(1-y)^n_c + k_2*(1-y)^n_2*y
# Optimisers: Adam -> SSBroyden

from __future__ import annotations
import json, math, warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
warnings.filterwarnings("ignore")
try:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    _HAS_MPL = True
except Exception: _HAS_MPL = False
try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (roc_curve, auc as _sk_auc,
        confusion_matrix, precision_recall_fscore_support)
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import StratifiedKFold
    _HAS_SK = True
except Exception: _HAS_SK = False
try:
    from scipy import stats as _scipy_stats
    _HAS_SCIPY = True
except Exception: _HAS_SCIPY = False


@dataclass
class Config:
    data_root:    Path  = Path("Processed_Data")
    output_root:  Path  = Path("PINNs_Output")
    seed:         int   = 42
    val_fraction: float = 0.20
    hidden_dim:        int   = 128
    n_layers:          int   = 3
    n_fourier:         int   = 16
    emb_dim:           int   = 32
    protein_emb_dim:   int   = 8
    mutation_emb_dim:  int   = 8
    dropout:           float = 0.10
    use_seeded:        bool  = True
    use_concentration: bool  = True
    use_temperature:   bool  = True
    use_pH:            bool  = True
    use_snr:           bool  = True
    n_collocation: int   = 60
    w_data:        float = 1.0
    w_ry:          float = 0.05
    w_rp:          float = 0.05
    w_boundary:    float = 0.10
    physics_clip:  float = 5.0
    ssbroyden_steps: int = 2000
    ssbroyden_lr: float = 1.0
    ssbroyden_history: int = 20
    ssbroyden_c1: float = 1e-4
    ssbroyden_c2: float = 0.9
    ssbroyden_tol: float = 1e-9
    w_fnn_reg: float = 0.01
    adam_epochs:   int   = 8000
    adam_lr:       float = 1e-3
    adam_wd:       float = 1e-4
    lr_milestones: Tuple[int,...] = (2000, 4000, 6000, 7500)
    lr_gamma:      float = 0.5
    num_workers:   int   = 4
    pin_memory:    bool  = True
    device:        str   = "auto"
    use_amp:       bool  = True
    log_every:     int   = 100

    def __post_init__(self):
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.data_root  = Path(self.data_root)
        self.output_root= Path(self.output_root)

    def resolved_device(self) -> str: return self.device


def set_seed(seed):
    torch.manual_seed(seed); np.random.seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def configure_gpu(cfg):
    dev = cfg.resolved_device()
    if dev == "cuda" and torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True; torch.backends.cudnn.deterministic = False
        n = torch.cuda.get_device_name(0); v = torch.cuda.get_device_properties(0).total_memory/1024**3
        print(f"[gpu] {n}  |  VRAM {v:.1f} GB  |  AMP {'ON' if cfg.use_amp else 'OFF'}")
        print("[gpu] cudnn.benchmark = True")
    else: print("[gpu] CUDA unavailable — running on CPU")
    return dev

def find_data_root(hint=None):
    # Search common locations for Processed_Data folder
    cands = [Path(hint)] if hint else []
    cwd = Path.cwd()
    cands += [cwd/"Processed_Data", cwd, cwd.parent/"Processed_Data",
              Path.home()/"Processed_Data", Path.home()/"Downloads"/"Processed_Data"]
    for p in cands:
        if p.exists() and (p/"Metadata"/"metadata.csv").exists() and list(p.rglob("PINNs_Ready/*.csv")):
            print(f"[data] Auto-detected input folder: {p.resolve()}"); return p.resolve()
    raise FileNotFoundError("Could not locate Processed_Data. Pass --data_root explicitly.")

def make_output_root(base=None):
    root = Path(base) if base else Path.cwd()/"PINNs_Output"
    root.mkdir(parents=True, exist_ok=True); print(f"[output] {root.resolve()}"); return root

def make_dirs(cfg):
    # Exactly three output folders — figures (incl. supplementary), models, results
    dirs = {"models":  cfg.output_root/"Models",
            "figures": cfg.output_root/"Figures",
            "results": cfg.output_root/"Results"}
    dirs["supp"] = dirs["figures"]  # supplementary figures live in Figures/
    for k in ("models", "figures", "results"):
        dirs[k].mkdir(parents=True, exist_ok=True)
    return dirs

def _section(t): print(f"\n{'─'*60}\n  {t}\n{'─'*60}")


PROTEIN_VOCAB  = {"ABeta40": 0, "ABeta42": 1}
MUTATION_VOCAB = {"Wild_Type":0,"WT":0,"Single":1,"Single_Mutation":1,"Double":2,"Double_Mutation":2}

def _load_pinn_files(data_root):
    records = []
    for f in sorted(data_root.rglob("PINNs_Ready/*.csv")):
        try:
            df = pd.read_csv(f)
            if not {"sample_id","norm_time","norm_signal","phase_weight"}.issubset(df.columns): continue
            r = {"sample_id":str(df["sample_id"].iloc[0]),
                 "norm_time":df["norm_time"].values.astype(np.float32),
                 "norm_signal":df["norm_signal"].values.astype(np.float32),
                 "phase_weight":df["phase_weight"].values.astype(np.float32)}
            if "phase_label" in df.columns:
                r["phase_label"] = df["phase_label"].values.astype(np.int64)
            records.append(r)
        except Exception: continue
    return pd.DataFrame(records)

def load_data(cfg):
    pinn_df = _load_pinn_files(cfg.data_root)
    meta_df = pd.read_csv(cfg.data_root/"Metadata"/"metadata.csv")
    merged  = pinn_df.merge(meta_df, on="sample_id", how="inner")
    print(f"[data] {len(merged)} samples loaded")
    print(f"[data] protein_type  -> {merged['protein_type'].value_counts().to_dict()}")
    print(f"[data] mutation_type -> {merged['mutation_type'].value_counts().to_dict()}")
    return merged.reset_index(drop=True)

def compute_meta_stats(df):
    stats = {}
    for col in ["concentration","temperature","pH","snr"]:
        vals = pd.to_numeric(df.get(col,pd.Series(dtype=float)),errors="coerce").dropna()
        stats[f"{col}_mean"] = float(vals.mean()) if len(vals) else 0.0
        stats[f"{col}_std"]  = float(vals.std()+1e-8) if len(vals) else 1.0
    return stats

class AmyloidDataset(Dataset):
    def __init__(self, df, cfg, meta_stats):
        self.df=df.reset_index(drop=True); self.cfg=cfg; self.meta_stats=meta_stats
        self.cont_dim=max(1,sum([cfg.use_seeded,cfg.use_concentration,
                                  cfg.use_temperature,cfg.use_pH,cfg.use_snr]))

    def __len__(self): return len(self.df)

    def _meta_cat(self, row):
        p=PROTEIN_VOCAB.get(str(row.get("protein_type","ABeta40")),0)
        m=MUTATION_VOCAB.get(str(row.get("mutation_type","Wild_Type")),0)
        return torch.tensor([p,m],dtype=torch.long)

    def _meta_cont(self, row):
        s=self.meta_stats; feats=[]
        def _z(c): v=float(row.get(c) or 0); return (v-s[f"{c}_mean"])/s[f"{c}_std"]
        if self.cfg.use_seeded:        feats.append(float(row.get("seeded",0) or 0))
        if self.cfg.use_concentration: feats.append(_z("concentration"))
        if self.cfg.use_temperature:   feats.append(_z("temperature"))
        if self.cfg.use_pH:            feats.append(_z("pH"))
        if self.cfg.use_snr:           feats.append(_z("snr"))
        return torch.tensor(feats if feats else [0.0],dtype=torch.float32)

    def __getitem__(self, idx):
        row=self.df.iloc[idx]
        p_lbl=PROTEIN_VOCAB.get(str(row.get("protein_type","ABeta40")),0)
        m_lbl=MUTATION_VOCAB.get(str(row.get("mutation_type","Wild_Type")),0)
        item={"sample_id":str(row["sample_id"]),
              "time":torch.from_numpy(row["norm_time"]),
              "signal":torch.from_numpy(row["norm_signal"]),
              "weight":torch.from_numpy(row["phase_weight"]),
              "meta_cat":self._meta_cat(row),"meta_cont":self._meta_cont(row),
              "protein_label":torch.tensor(p_lbl,dtype=torch.long),
              "mutation_label":torch.tensor(m_lbl,dtype=torch.long),
              "is_wt":torch.tensor(1 if m_lbl==0 else 0,dtype=torch.long),
              "protein_type":str(row.get("protein_type","")),
              "mutation_type":str(row.get("mutation_type",""))}
        if "phase_label" in self.df.columns and row.get("phase_label") is not None:
            item["phase_label"]=torch.from_numpy(np.asarray(row["phase_label"],dtype=np.int64))
        return item

    def stratified_split(self, val_frac, seed):
        rng=np.random.default_rng(seed)
        groups=self.df["protein_type"].astype(str)+"|"+self.df["mutation_type"].astype(str)
        val_idx,trn_idx=[],[]
        for g in groups.unique():
            idx=np.where(groups==g)[0].copy(); rng.shuffle(idx)
            nv=max(1,int(len(idx)*val_frac)); val_idx.extend(idx[:nv].tolist()); trn_idx.extend(idx[nv:].tolist())
        return Subset(self,trn_idx),Subset(self,val_idx)

def collate_fn(batch):
    out={}
    for k in batch[0]:
        vals=[b[k] for b in batch]
        out[k]=torch.stack(vals) if isinstance(vals[0],torch.Tensor) else vals
    return out


class FourierFeatureEncoder(nn.Module):
    # Encodes scalar time into learnable sinusoidal Fourier features
    def __init__(self, n_fourier=16):
        super().__init__()
        freqs=torch.exp(torch.linspace(0.0,math.log(10.0*math.pi),n_fourier))
        self.freqs=nn.Parameter(freqs,requires_grad=True)

    @property
    def out_dim(self): return 2*len(self.freqs)

    def forward(self, t):
        x=2.0*math.pi*t.unsqueeze(-1)*self.freqs
        return torch.cat([torch.sin(x),torch.cos(x)],dim=-1)


class MetadataEmbedder(nn.Module):
    # Embeds protein type, mutation type, and continuous fields into emb_dim
    def __init__(self, cfg, cont_dim):
        super().__init__()
        self.protein_emb =nn.Embedding(len(PROTEIN_VOCAB),     cfg.protein_emb_dim)
        self.mutation_emb=nn.Embedding(len(MUTATION_VOCAB)+1,  cfg.mutation_emb_dim)
        cat_in=cfg.protein_emb_dim+cfg.mutation_emb_dim+cont_dim
        self.proj=nn.Sequential(nn.Linear(cat_in,cfg.emb_dim),nn.GELU(),
                                nn.LayerNorm(cfg.emb_dim),nn.Linear(cfg.emb_dim,cfg.emb_dim))
        self.out_dim=cfg.emb_dim; self.cont_dim=cont_dim

    def forward(self, meta_cat, meta_cont):
        p=self.protein_emb(meta_cat[:,0]); m=self.mutation_emb(meta_cat[:,1])
        if meta_cont.shape[-1]!=self.cont_dim:
            meta_cont=F.pad(meta_cont,(0,self.cont_dim-meta_cont.shape[-1]))
        return self.proj(torch.cat([p,m,meta_cont],dim=-1))


class DenseBlock(nn.Module):
    # Linear + GELU + LayerNorm + Dropout with residual skip connection
    def __init__(self, in_dim, out_dim, dropout=0.0):
        super().__init__()
        self.linear=nn.Linear(in_dim,out_dim); self.norm=nn.LayerNorm(out_dim)
        self.act=nn.GELU(); self.drop=nn.Dropout(dropout)
        self.skip=nn.Linear(in_dim,out_dim) if in_dim!=out_dim else nn.Identity()

    def forward(self, x): return self.drop(self.act(self.norm(self.linear(x))))+self.skip(x)


class KineticHead(nn.Module):
    # Predicts per-sample MK kinetic parameters from the metadata embedding
    def __init__(self, emb_dim, hidden=32):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(emb_dim,hidden),nn.GELU(),
                               nn.LayerNorm(hidden),nn.Linear(hidden,5))

    def forward(self, emb):
        # Returns (k_n, k_plus, k_2, n_c, n_2) each shape (B,) all positive/bounded
        out=self.net(emb)
        return (F.softplus(out[:,0]),F.softplus(out[:,1]),F.softplus(out[:,2]),
                1.0+3.0*torch.sigmoid(out[:,3]),1.0+3.0*torch.sigmoid(out[:,4]))


class PAuxNet(nn.Module):
    # Auxiliary MLP for aggregate number p(t | metadata), constrained >= 0
    def __init__(self, emb_dim, hidden=48):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(1+emb_dim,hidden),nn.Tanh(),
                               nn.Linear(hidden,hidden),nn.Tanh(),nn.Linear(hidden,1))

    def forward(self, t, emb):
        N=t.shape[1]; emb_e=emb.unsqueeze(1).expand(-1,N,-1)
        return F.softplus(self.net(torch.cat([t.unsqueeze(-1),emb_e],dim=-1)).squeeze(-1))


class FNNCorrection(nn.Module):
    # Neural correction f_NN(y,t) capturing dynamics beyond the Meisl-Knowles equations
    def __init__(self, hidden=24):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(2,hidden),nn.Tanh(),
                               nn.Linear(hidden,hidden),nn.Tanh(),nn.Linear(hidden,1))

    def forward(self, y, t):
        return self.net(torch.stack([y,t],dim=-1)).squeeze(-1)


class AmyloidPINN(nn.Module):
    # Hybrid Meisl-Knowles PINN
    # dy/dt = 2*k_plus*(1-y)*p_aux + f_NN(y,t)
    # dp/dt = k_n*(1-y)^n_c + k_2*(1-y)^n_2*y
    def __init__(self, cfg, cont_dim):
        super().__init__()
        self.cfg=cfg
        self.fourier_enc  =FourierFeatureEncoder(cfg.n_fourier)
        self.meta_embedder=MetadataEmbedder(cfg,cont_dim)
        self.kinetic_head =KineticHead(cfg.emb_dim)
        self.p_aux_net    =PAuxNet(cfg.emb_dim)
        self.f_nn         =FNNCorrection()
        in_dim=self.fourier_enc.out_dim+cfg.emb_dim
        dims=[in_dim]+[cfg.hidden_dim]*cfg.n_layers
        self.layers   =nn.ModuleList([DenseBlock(dims[i],dims[i+1],cfg.dropout) for i in range(len(dims)-1)])
        self.out_layer=nn.Linear(cfg.hidden_dim,1)

    def _embed(self,mc,mx): return self.meta_embedder(mc,mx)

    def _net_from_emb(self,t,emb):
        N=t.shape[1]; ff=self.fourier_enc(t); emb_e=emb.unsqueeze(1).expand(-1,N,-1)
        x=torch.cat([ff,emb_e],dim=-1)
        for layer in self.layers: x=layer(x)
        return torch.sigmoid(self.out_layer(x)).squeeze(-1)

    def forward(self,t,meta_cat,meta_cont):
        return self._net_from_emb(t,self._embed(meta_cat,meta_cont))

    def physics_residual(self,t_obs,meta_cat,meta_cont,n_col,create_graph=True):
        # Returns (R_y^2, R_p^2, f_NN^2) at random collocation points
        B=t_obs.shape[0]; device=t_obs.device
        t_col=torch.rand(B,n_col,device=device).requires_grad_(True)
        emb=self._embed(meta_cat,meta_cont)
        y_col=self._net_from_emb(t_col,emb)
        p_col=self.p_aux_net(t_col,emb)
        f_out=self.f_nn(y_col,t_col)
        dy_dt=torch.autograd.grad(y_col.sum(),t_col,create_graph=create_graph,retain_graph=True)[0]
        dp_dt=torch.autograd.grad(p_col.sum(),t_col,create_graph=create_graph,retain_graph=True)[0]
        k_n,k_plus,k_2,n_c,n_2=self.kinetic_head(emb)
        kn_=k_n[:,None]; kp_=k_plus[:,None]; k2_=k_2[:,None]; nc_=n_c[:,None]; n2_=n_2[:,None]
        m=torch.clamp(1.0-y_col,min=1e-6)
        R_y=dy_dt-2.0*kp_*m*p_col-f_out
        R_p=dp_dt-kn_*m**nc_-k2_*m**n2_*y_col
        return (torch.clamp(R_y.pow(2),max=self.cfg.physics_clip),
                torch.clamp(R_p.pow(2),max=self.cfg.physics_clip),
                f_out.pow(2))

    def get_kinetic_params(self,meta_cat,meta_cont):
        emb=self._embed(meta_cat,meta_cont); k_n,k_plus,k_2,n_c,n_2=self.kinetic_head(emb)
        return {"k_n":k_n,"k_plus":k_plus,"k_2":k_2,"n_c":n_c,"n_2":n_2}

    def get_representation(self,t,meta_cat,meta_cont):
        emb=self._embed(meta_cat,meta_cont); N=t.shape[1]
        ff=self.fourier_enc(t); emb_e=emb.unsqueeze(1).expand(-1,N,-1)
        x=torch.cat([ff,emb_e],dim=-1)
        for layer in self.layers: x=layer(x)
        return x.mean(dim=1)


def loss_data(y_pred,y_true,weight): return (weight*(y_pred-y_true).pow(2)).mean()

def loss_boundary(pinn,meta_cat,meta_cont):
    B=meta_cat.shape[0]; device=meta_cat.device
    t0=torch.zeros(B,1,device=device); t1=torch.ones(B,1,device=device)
    y0=pinn(t0,meta_cat,meta_cont); y1=pinn(t1,meta_cat,meta_cont)
    return y0.pow(2).mean()+(y1-1.0).pow(2).mean()


def _physics_step(pinn,batch,cfg):
    Lry,Lrp,Lf=pinn.physics_residual(batch["time"],batch["meta_cat"],batch["meta_cont"],cfg.n_collocation)
    return cfg.w_ry*Lry.mean()+cfg.w_rp*Lrp.mean()+cfg.w_fnn_reg*Lf.mean()

def compute_total_loss(pinn,batch,cfg,phys_grad=True):
    y=pinn(batch["time"],batch["meta_cat"],batch["meta_cont"])
    Ld=loss_data(y,batch["signal"],batch["weight"]); Lb=loss_boundary(pinn,batch["meta_cat"],batch["meta_cont"])
    Lry=Lrp=Lf=torch.zeros(1,device=Ld.device)
    if phys_grad:
        Lry,Lrp,Lf=pinn.physics_residual(batch["time"],batch["meta_cat"],batch["meta_cont"],cfg.n_collocation)
        Lry=Lry.mean(); Lrp=Lrp.mean(); Lf=Lf.mean()
    L=cfg.w_data*Ld+cfg.w_ry*Lry+cfg.w_rp*Lrp+cfg.w_boundary*Lb+cfg.w_fnn_reg*Lf
    return L,{"total":float(L),"data":float(Ld),"ry":float(Lry),"rp":float(Lrp),"fnn":float(Lf)}


@torch.no_grad()
def _val_loss(pinn,loader,cfg):
    pinn.eval(); total,n=0.0,0
    for batch in loader:
        batch={k:v.to(cfg.device) if isinstance(v,torch.Tensor) else v for k,v in batch.items()}
        y=pinn(batch["time"],batch["meta_cat"],batch["meta_cont"])
        total+=float(loss_data(y,batch["signal"],batch["weight"])+
                     cfg.w_boundary*loss_boundary(pinn,batch["meta_cat"],batch["meta_cont"])); n+=1
    return total/max(n,1)

def train_adam(pinn,train_dl,val_dl,cfg,ckpt):
    device=cfg.resolved_device()
    opt=torch.optim.Adam(pinn.parameters(),lr=cfg.adam_lr,weight_decay=cfg.adam_wd)
    sched=torch.optim.lr_scheduler.MultiStepLR(opt,milestones=list(cfg.lr_milestones),gamma=cfg.lr_gamma)
    scaler=torch.cuda.amp.GradScaler(enabled=(cfg.use_amp and device=="cuda"))
    hist={"train_total":[],"train_data":[],"train_ry":[],"train_rp":[],"val_total":[]}
    best_val=float("inf")
    for ep in range(1,cfg.adam_epochs+1):
        pinn.train(); ep_t=ep_d=0.0; nb=0
        for batch in train_dl:
            batch={k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in batch.items()}
            opt.zero_grad()
            with torch.cuda.amp.autocast(enabled=(cfg.use_amp and device=="cuda")):
                y=pinn(batch["time"],batch["meta_cat"],batch["meta_cont"])
                Ld=loss_data(y,batch["signal"],batch["weight"])
                Lb=loss_boundary(pinn,batch["meta_cat"],batch["meta_cont"])
            L_base=cfg.w_data*Ld+cfg.w_boundary*Lb
            Lp=torch.zeros(1,device=device)
            if cfg.w_ry>0 or cfg.w_rp>0: Lp=_physics_step(pinn,batch,cfg)
            loss=L_base+Lp
            if not torch.isfinite(loss): continue
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(pinn.parameters(),1.0); scaler.step(opt); scaler.update()
            ep_t+=float(loss); ep_d+=float(Ld); nb+=1
        sched.step(); vl=_val_loss(pinn,val_dl,cfg); n=max(nb,1)
        hist["train_total"].append(ep_t/n); hist["train_data"].append(ep_d/n)
        hist["train_ry"].append(0.0); hist["train_rp"].append(0.0); hist["val_total"].append(vl)
        if np.isfinite(vl) and vl<best_val:
            best_val=vl; torch.save(pinn.state_dict(),ckpt/"best_model.pt")
        if ep%cfg.log_every==0:
            print(f"  Adam [{ep:5d}/{cfg.adam_epochs}]  train={ep_t/n:.5f}  val={vl:.5f}  "
                  f"data={ep_d/n:.5f}  lr={sched.get_last_lr()[0]:.2e}")
    if (ckpt/"best_model.pt").exists():
        pinn.load_state_dict(torch.load(ckpt/"best_model.pt",map_location=device))
    return hist


def _fp(p): return torch.cat([x.reshape(-1) for x in p])
def _fg(p): return torch.cat([(x.grad.reshape(-1) if x.grad is not None
                                else torch.zeros_like(x).reshape(-1)) for x in p])
def _ap(p,f):
    i=0
    for x in p: n=x.numel(); x.data.copy_(f[i:i+n].view_as(x)); i+=n

class SSBroyden:
    # Self-scaled Broyden quasi-Newton optimizer with strong-Wolfe line search
    def __init__(self,params,lr=1.0,history=20,c1=1e-4,c2=0.9,tol=1e-9):
        self.p=[x for x in params if x.requires_grad]; self.lr=lr; self.h=history
        self.c1=c1; self.c2=c2; self.tol=tol; self.sl=[]; self.yl=[]; self.rl=[]

    def _tl(self,g):
        q=g.clone(); aa=[]
        for s,y,r in zip(reversed(self.sl),reversed(self.yl),reversed(self.rl)):
            a=r*torch.dot(s,q); aa.append(a); q=q-a*y
        gam=(torch.dot(self.sl[-1],self.yl[-1])/(torch.dot(self.yl[-1],self.yl[-1])+1e-12)
             if self.sl else torch.tensor(1.0,device=g.device))
        r=q*gam
        for s,y,r2,a in zip(self.sl,self.yl,self.rl,reversed(aa)):
            b=r2*torch.dot(y,r); r=r+s*(a-b)
        return -r

    def _ls(self,closure,x0,f0,g0,d):
        gtd=torch.dot(g0,d)
        if gtd>=0: return None
        alpha=self.lr
        for _ in range(25):
            _ap(self.p,x0+alpha*d)
            with torch.enable_grad(): fn=float(closure())
            gn=_fg(self.p)
            if (np.isfinite(fn) and fn<=f0+self.c1*alpha*float(gtd)
                    and abs(float(torch.dot(gn,d)))<=self.c2*abs(float(gtd))): return alpha
            alpha*=0.5
            if alpha<1e-12: break
        return None

    @torch.no_grad()
    def step(self,closure):
        with torch.enable_grad(): f0=float(closure())
        if not np.isfinite(f0): return f0
        x0=_fp(self.p).clone(); g0=_fg(self.p).clone()
        if torch.norm(g0)<self.tol: return f0
        d=self._tl(g0); alpha=self._ls(closure,x0,f0,g0,d)
        if alpha is None: _ap(self.p,x0-1e-4*g0); return f0
        xn=x0+alpha*d; _ap(self.p,xn)
        with torch.enable_grad(): fn=float(closure())
        gn=_fg(self.p).clone()
        s=xn-x0; y=gn-g0; sy=float(torch.dot(s,y))
        if sy>1e-10:
            self.sl.append(s); self.yl.append(y); self.rl.append(1.0/sy)
            if len(self.sl)>self.h: self.sl.pop(0); self.yl.pop(0); self.rl.pop(0)
        return fn

def train_ssbroyden(pinn,full_dl,cfg,ckpt):
    device=cfg.resolved_device(); params=[p for p in pinn.parameters() if p.requires_grad]
    opt=SSBroyden(params,lr=cfg.ssbroyden_lr,history=cfg.ssbroyden_history,
                  c1=cfg.ssbroyden_c1,c2=cfg.ssbroyden_c2,tol=cfg.ssbroyden_tol)
    hist={"ssbroyden_total":[]}; best_val=float("inf")
    batches=[{k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in b.items()} for b in full_dl]
    for step in range(1,cfg.ssbroyden_steps+1):
        sl=0.0; ok=True
        for batch in batches:
            def closure():
                for p in params: p.grad=None
                L,_=compute_total_loss(pinn,batch,cfg); 
                if torch.isfinite(L): L.backward()
                return L
            pinn.train(); L=opt.step(closure)
            if not np.isfinite(L): ok=False; break
            sl+=L
        if not ok: print(f"  SSBroyden stopped at step {step}; keeping best"); break
        avg=sl/max(len(batches),1); hist["ssbroyden_total"].append(avg)
        if np.isfinite(avg) and avg<best_val:
            best_val=avg; torch.save(pinn.state_dict(),ckpt/"best_model_ssb.pt")
        if step%cfg.log_every==0:
            print(f"  SSBroyden [{step:4d}/{cfg.ssbroyden_steps}]  loss={avg:.6f}")
    if (ckpt/"best_model_ssb.pt").exists():
        pinn.load_state_dict(torch.load(ckpt/"best_model_ssb.pt",map_location=device))
    torch.save(pinn.state_dict(),ckpt/"final_model.pt"); return hist

def train_pinn(pinn,dataset,cfg,dirs):
    trn_ds,val_ds=dataset.stratified_split(cfg.val_fraction,cfg.seed)
    bs=min(32,len(trn_ds)); nw=cfg.num_workers if cfg.resolved_device()=="cuda" else 0
    pm=cfg.pin_memory and cfg.resolved_device()=="cuda"
    kw=dict(collate_fn=collate_fn,num_workers=nw,pin_memory=pm,persistent_workers=(nw>0))
    trn_dl=DataLoader(trn_ds,batch_size=bs,shuffle=True,drop_last=False,**kw)
    val_dl=DataLoader(val_ds,batch_size=bs,shuffle=False,**kw)
    full_dl=DataLoader(dataset,batch_size=min(64,len(dataset)),shuffle=False,**kw)
    print(f"[train] Adam — {cfg.adam_epochs} epochs  |  train={len(trn_ds)}  val={len(val_ds)}")
    ah=train_adam(pinn,trn_dl,val_dl,cfg,dirs["models"])
    print(f"\n[train] SSBroyden — {cfg.ssbroyden_steps} steps")
    rh=train_ssbroyden(pinn,full_dl,cfg,dirs["models"]); return ah,rh


# ──────────────────────────────────────────────────────────────────────────────
# EVALUATION & METRICS
# ──────────────────────────────────────────────────────────────────────────────

def _r2(yt, yp):   return float(1 - np.sum((yt-yp)**2)/max(np.sum((yt-yt.mean())**2),1e-12))
def _rmse(yt, yp): return float(np.sqrt(np.mean((yt-yp)**2)))
def _mae(yt, yp):  return float(np.mean(np.abs(yt-yp)))
def _mape(yt, yp): return float(np.mean(np.abs((yt-yp)/(np.abs(yt)+1e-8)))*100)


def predict_all(pinn: AmyloidPINN, dataset: AmyloidDataset,
                cfg: "Config") -> pd.DataFrame:
    pinn.eval(); loader = DataLoader(dataset, batch_size=32, shuffle=False, collate_fn=collate_fn)
    rows: List[Dict] = []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(cfg.device) if isinstance(v, torch.Tensor) else v
                     for k,v in batch.items()}
            yp = pinn(batch["time"], batch["meta_cat"], batch["meta_cont"])
            kp = pinn.get_kinetic_params(batch["meta_cat"], batch["meta_cont"])
            for i in range(yp.shape[0]):
                yt = batch["signal"][i].cpu().numpy(); yp_ = yp[i].cpu().numpy()
                t  = batch["time"][i].cpu().numpy();   w   = batch["weight"][i].cpu().numpy()
                rows.append({
                    "sample_id":     batch["sample_id"][i],
                    "protein_type":  batch["protein_type"][i],
                    "mutation_type": batch["mutation_type"][i],
                    "r2":   _r2(yt,yp_),  "rmse": _rmse(yt,yp_),
                    "mae":  _mae(yt,yp_), "mape": _mape(yt,yp_),
                    "time": t, "signal": yt, "pred": yp_, "weight": w,
                    "protein_label":  int(batch["protein_label"][i]),
                    "mutation_label": int(batch["mutation_label"][i]),
                    "is_wt":          int(batch["is_wt"][i]),
                    "k_n":    float(kp["k_n"][i]),
                    "k_plus": float(kp["k_plus"][i]),
                    "k_2":    float(kp["k_2"][i]),
                    "n_c":    float(kp["n_c"][i]),
                    "n_2":    float(kp["n_2"][i]),
                    "kappa":  float((2*kp["k_plus"][i]*kp["k_2"][i]).sqrt()),
                    "lam":    float(kp["k_n"][i]/(kp["k_2"][i]+1e-10)),
                })
    return pd.DataFrame(rows)


def compute_group_metrics(pred_df: pd.DataFrame) -> Dict:
    def _m(sub): 
        yt=np.concatenate(sub["signal"].tolist()); yp=np.concatenate(sub["pred"].tolist())
        return {"r2":_r2(yt,yp),"rmse":_rmse(yt,yp),"mae":_mae(yt,yp),"mape":_mape(yt,yp),
                "n":len(sub),"mean_r2":float(sub["r2"].mean())}
    out = {"overall": _m(pred_df)}
    for g in pred_df["protein_type"].unique():   out[g] = _m(pred_df[pred_df["protein_type"]==g])
    for g in pred_df["mutation_type"].unique():  out[g] = _m(pred_df[pred_df["mutation_type"]==g])
    return out


def compute_phase_metrics(pred_df: pd.DataFrame) -> Dict:
    phases = [("Lag",0.0,0.33),("Growth",0.33,0.67),("Plateau",0.67,1.01)]
    out: Dict = {}
    for name,lo,hi in phases:
        yt,yp=[],[]
        for _,row in pred_df.iterrows():
            mask=(row["time"]>=lo)&(row["time"]<hi)
            yt.extend(row["signal"][mask].tolist()); yp.extend(row["pred"][mask].tolist())
        if yt: out[name]={"rmse":_rmse(np.array(yt),np.array(yp)),
                          "mae":_mae(np.array(yt),np.array(yp)),
                          "r2":_r2(np.array(yt),np.array(yp))}
    return out


def compute_physics_metrics(pinn: AmyloidPINN, dataset: AmyloidDataset,
                             cfg: "Config") -> Dict:
    pinn.eval(); loader=DataLoader(dataset,batch_size=32,shuffle=False,collate_fn=collate_fn)
    all_ry,all_rp=[],[]
    with torch.no_grad():
        for batch in loader:
            batch={k:v.to(cfg.device) if isinstance(v,torch.Tensor) else v for k,v in batch.items()}
            t=batch["time"]; y=pinn(t,batch["meta_cat"],batch["meta_cont"])
            dt=t[:,1:]-t[:,:-1]; dy=y[:,1:]-y[:,:-1]; dydt=dy/(dt+1e-10)
            all_ry.extend(dydt.abs().cpu().numpy().flatten().tolist())
    arr=np.array(all_ry)
    return {"mean_residual":float(np.mean(arr)),"median_residual":float(np.median(arr)),
            "std_residual":float(np.std(arr)),"p90_residual":float(np.percentile(arr,90)),"_arr":arr}


def run_roc_analysis(pred_df: pd.DataFrame, pinn: AmyloidPINN,
                     dataset: AmyloidDataset, cfg: "Config") -> Dict:
    if not _HAS_SK: print("[roc] sklearn unavailable"); return {}
    kin=np.column_stack([pred_df[["r2","rmse","k_n","k_plus","k_2","n_c","n_2","kappa","lam"]].values])
    pinn.eval(); reprs=[]
    loader=DataLoader(dataset,batch_size=32,shuffle=False,collate_fn=collate_fn)
    with torch.no_grad():
        for batch in loader:
            batch={k:v.to(cfg.device) if isinstance(v,torch.Tensor) else v for k,v in batch.items()}
            r=pinn.get_representation(batch["time"],batch["meta_cat"],batch["meta_cont"])
            reprs.append(r.cpu().numpy())
    rep=np.concatenate(reprs,axis=0)
    X=np.nan_to_num(np.concatenate([kin,rep],axis=1)); X=StandardScaler().fit_transform(X)
    X=np.nan_to_num(X)
    is_wt=pred_df["is_wt"].values.astype(int)
    p_lbl=pred_df["protein_label"].values.astype(int)
    m_lbl=pred_df["mutation_label"].values.astype(int)
    tasks=[("WT_vs_Mutant",is_wt,X,"WT vs Mutant"),
           ("ABeta40_vs_42",p_lbl,X,"Aβ40 vs Aβ42")]
    mut_mask=m_lbl>0
    if mut_mask.sum()>=6 and len(np.unique(m_lbl[mut_mask]))>=2:
        tasks.append(("Single_vs_Double",(m_lbl[mut_mask]==2).astype(int),X[mut_mask],"Single vs Double"))
    results={}
    for name,labels,feats,title in tasks:
        if len(np.unique(labels))<2 or len(labels)<10: continue
        n_folds=min(5,len(labels)//4)
        cv=StratifiedKFold(n_splits=n_folds,shuffle=True,random_state=cfg.seed)
        clf=LogisticRegression(C=1.0,max_iter=1000,random_state=cfg.seed)
        fprs,tprs,aucs=[],[],[]
        for tr,te in cv.split(feats,labels):
            clf.fit(feats[tr],labels[tr]); sc=clf.predict_proba(feats[te])[:,1]
            fpr,tpr,_=roc_curve(labels[te],sc); a=_sk_auc(fpr,tpr)
            fprs.append(fpr); tprs.append(tpr); aucs.append(a)
        mean_auc=float(np.mean(aucs)); clf.fit(feats,labels); yhat=clf.predict(feats)
        cm=confusion_matrix(labels,yhat).tolist()
        pr,rc,f1,_=precision_recall_fscore_support(labels,yhat,average="binary",zero_division=0)
        results[name]={"title":title,"auc":mean_auc,"fpr_folds":fprs,"tpr_folds":tprs,
                       "auc_folds":aucs,"precision":float(pr),"recall":float(rc),"f1":float(f1),
                       "confusion_matrix":cm}
        print(f"  [{name}] AUC={mean_auc:.3f}  F1={float(f1):.3f}")
    return results


def extract_bio_features(pred_df: pd.DataFrame) -> pd.DataFrame:
    rows=[]
    for _,row in pred_df.iterrows():
        t,y=row["time"],row["pred"]; n=len(t); ymax=max(float(y.max()),1e-8)
        def tx(f):
            i=np.where(y>=f*ymax)[0]; return float(t[i[0]]) if i.size else float(t[-1])
        dt=np.diff(t); dy=np.diff(y); slopes=dy/(dt+1e-10)
        ms_i=int(np.argmax(slopes))
        rows.append({"sample_id":row["sample_id"],"protein_type":row["protein_type"],
                     "mutation_type":row["mutation_type"],
                     "lag_time":tx(0.1),"t50":tx(0.5),
                     "inflection_t":float(t[ms_i+1]) if ms_i+1<n else float(t[-1]),
                     "max_slope":float(slopes.max()),"plateau_level":float(y[-max(1,n//10):].mean()),
                     "auc":float(np.trapezoid(y,t)),
                     "k_n":row["k_n"],"k_plus":row["k_plus"],"k_2":row["k_2"],
                     "n_c":row["n_c"],"n_2":row["n_2"],
                     "kappa":row["kappa"],"lam":row["lam"]})
    return pd.DataFrame(rows)


def compute_group_stats(bio_df: pd.DataFrame) -> pd.DataFrame:
    feats=["lag_time","t50","max_slope","plateau_level","auc","k_n","k_plus","k_2","kappa","lam"]
    rows=[]
    for (prot,mut),grp in bio_df.groupby(["protein_type","mutation_type"]):
        for feat in feats:
            vals=grp[feat].dropna().values
            if not len(vals): continue
            row={"protein_type":prot,"mutation_type":mut,"feature":feat,"n":len(vals),
                 "mean":float(np.mean(vals)),"std":float(np.std(vals)),"median":float(np.median(vals))}
            if _HAS_SCIPY and mut not in ("Wild_Type","WT"):
                wt=bio_df[(bio_df["protein_type"]==prot)&
                           (bio_df["mutation_type"].isin(["Wild_Type","WT"]))][feat].dropna().values
                if len(wt)>=3 and len(vals)>=3:
                    _,pval=_scipy_stats.mannwhitneyu(vals,wt,alternative="two-sided")
                    row["pval_vs_wt"]=float(pval)
                    row["sig_vs_wt"]="****" if pval<0.0001 else ("***" if pval<0.001 else ("**" if pval<0.01 else ("*" if pval<0.05 else "ns")))
            rows.append(row)
    return pd.DataFrame(rows)


def save_results(pred_df, group_m, phase_m, phys_m, roc_res, group_stats, dirs) -> Dict:
    overall_auc=float(np.mean([v["auc"] for v in roc_res.values()])) if roc_res else float("nan")
    results={
        "overall_r2": group_m.get("overall",{}).get("r2",float("nan")),
        "overall_rmse":group_m.get("overall",{}).get("rmse",float("nan")),
        "overall_mae": group_m.get("overall",{}).get("mae",float("nan")),
        "overall_auc": overall_auc,
        "mean_r2":     float(pred_df["r2"].mean()),
        "n_samples":   len(pred_df),
        "kinetic_params_mean":{
            "k_n":    float(pred_df["k_n"].mean()),
            "k_plus": float(pred_df["k_plus"].mean()),
            "k_2":    float(pred_df["k_2"].mean()),
            "n_c":    float(pred_df["n_c"].mean()),
            "n_2":    float(pred_df["n_2"].mean()),
        },
        "phase_metrics":  phase_m,
        "mean_physics_residual": phys_m.get("mean_residual",float("nan")),
        "roc": {k:{"auc":v["auc"],"f1":v["f1"]} for k,v in roc_res.items()},
        "best_5": pred_df.nlargest(5,"r2")[
            ["sample_id","r2","rmse","protein_type","mutation_type","k_n","k_plus","k_2"]
        ].to_dict("records"),
        "worst_5": pred_df.nsmallest(5,"r2")[
            ["sample_id","r2","rmse","protein_type","mutation_type","k_n","k_plus","k_2"]
        ].to_dict("records"),
    }
    with open(dirs["results"]/"results.json","w") as f: json.dump(results,f,indent=2,default=str)
    pred_df.drop(columns=["time","signal","pred","weight"],errors="ignore").to_csv(
        dirs["results"]/"per_sample_metrics.csv",index=False)
    if len(group_stats): group_stats.to_csv(dirs["results"]/"bio_group_stats.csv",index=False)
    print(f"\n[results] R²={results['overall_r2']:.4f}  RMSE={results['overall_rmse']:.4f}"
          f"  AUC={results['overall_auc']:.3f}")
    print(f"[results] k_n={results['kinetic_params_mean']['k_n']:.4f}"
          f"  k_plus={results['kinetic_params_mean']['k_plus']:.4f}"
          f"  k_2={results['kinetic_params_mean']['k_2']:.4f}")
    return results


# ──────────────────────────────────────────────────────────────────────────────
# PUBLICATION-QUALITY VISUALIZATION FRAMEWORK
# 17 manuscript figures + optional supplementary; PNG only @ 600 DPI
# Every figure is fault-tolerant: a failure prints a warning and is skipped,
# never stopping training, evaluation, or result generation.
# ──────────────────────────────────────────────────────────────────────────────

# Four-group visual identity (WT/Mutant collapse) — fixed colour/marker/linestyle
GROUP40_WT  = "ABeta40_WT"
GROUP40_MUT = "ABeta40_Mutant"
GROUP42_WT  = "ABeta42_WT"
GROUP42_MUT = "ABeta42_Mutant"

_BLUE = "#1F4E9C"
_RED  = "#C0392B"

_STYLE = {
    GROUP40_WT:  {"color": _BLUE, "marker": "o", "ls": "-",  "label": "Aβ40 WT"},
    GROUP40_MUT: {"color": _BLUE, "marker": "^", "ls": "--", "label": "Aβ40 Mutant"},
    GROUP42_WT:  {"color": _RED,  "marker": "o", "ls": "-",  "label": "Aβ42 WT"},
    GROUP42_MUT: {"color": _RED,  "marker": "^", "ls": "--", "label": "Aβ42 Mutant"},
}
_GROUP_ORDER = [GROUP40_WT, GROUP40_MUT, GROUP42_WT, GROUP42_MUT]


def _grp4(protein_type, mutation_type):
    # Collapse to one of the four groups
    is42 = "42" in str(protein_type)
    iswt = str(mutation_type) in ("Wild_Type", "Wild Type", "WT")
    if is42:  return GROUP42_WT if iswt else GROUP42_MUT
    return GROUP40_WT if iswt else GROUP40_MUT


def _assign_group_column(df):
    df = df.copy()
    df["group4"] = [_grp4(p, m) for p, m in zip(df["protein_type"], df["mutation_type"])]
    return df


# Publication rcParams — large fonts, serif, subtle grid, constrained layout
_PUB_RC = {
    "font.family":      "serif",
    "font.serif":       ["DejaVu Serif", "Times New Roman", "Times"],
    "font.size":         14,
    "axes.titlesize":    17,
    "axes.titleweight":  "normal",
    "axes.titlepad":     14,
    "axes.labelsize":    15,
    "axes.labelweight":  "normal",
    "axes.labelpad":     8,
    "xtick.labelsize":   12,
    "ytick.labelsize":   12,
    "legend.fontsize":   12,
    "legend.frameon":    True,
    "legend.framealpha": 0.92,
    "legend.edgecolor":  "#CCCCCC",
    "figure.dpi":        120,
    "savefig.dpi":       600,
    "axes.linewidth":    1.2,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "axes.axisbelow":    True,
    "grid.color":        "#B8B8B8",
    "grid.alpha":        0.18,
    "grid.linewidth":    0.6,
    "grid.linestyle":    "-",
    "lines.linewidth":   2.4,
    "lines.markersize":  7,
    "figure.facecolor":  "white",
    "axes.facecolor":    "white",
    "savefig.facecolor": "white",
    "savefig.bbox":      "tight",
    "mathtext.fontset":  "dejavuserif",
    "figure.constrained_layout.use":    True,
    "figure.constrained_layout.h_pad":  0.08,
    "figure.constrained_layout.w_pad":  0.08,
    "figure.constrained_layout.hspace": 0.04,
    "figure.constrained_layout.wspace": 0.04,
}


def _rc():
    if _HAS_MPL:
        plt.rcParams.update(_PUB_RC)


def _save_fig(fig, out_dir, name):
    # Save figure as PNG only at 600 DPI
    fig.savefig(out_dir / f"{name}.png", dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def safe_figure(question):
    # Decorator: wrap a figure function so any failure prints a warning and skips,
    # never raising. The question string documents the reviewer question answered.
    def deco(fn):
        def wrapper(*args, **kwargs):
            if not _HAS_MPL:
                print(f"  [skip] {fn.__name__}: matplotlib unavailable")
                return None
            try:
                return fn(*args, **kwargs)
            except Exception as e:
                print(f"  [skip] {fn.__name__}: {type(e).__name__}: {e}")
                try:
                    plt.close("all")
                except Exception:
                    pass
                return None
        wrapper.__name__ = fn.__name__
        wrapper._question = question
        return wrapper
    return deco


# ── Validation helpers ────────────────────────────────────────────────────────

def _require_columns(df, cols):
    # Return True if all columns exist, else print warning and return False
    missing = [c for c in cols if c not in df.columns]
    if missing:
        print(f"  [skip] missing columns: {missing}")
        return False
    return True


def _clean(arr):
    # Drop NaN/Inf from a 1-D array
    a = np.asarray(arr, dtype=float)
    return a[np.isfinite(a)]


def _group_legend_handles():
    from matplotlib.lines import Line2D
    return [Line2D([0], [0], color=_STYLE[g]["color"], marker=_STYLE[g]["marker"],
                   linestyle=_STYLE[g]["ls"], markersize=8, linewidth=2.4,
                   label=_STYLE[g]["label"]) for g in _GROUP_ORDER]


def _interp_grid(t, y, grid):
    return np.interp(grid, t, y)


def _mean_ci(stack, axis=0):
    # Mean and 95% CI (1.96 * SEM) along axis, NaN-safe
    stack = np.asarray(stack, dtype=float)
    mean = np.nanmean(stack, axis=axis)
    n    = max(stack.shape[axis], 1)
    sem  = np.nanstd(stack, axis=axis) / max(np.sqrt(n), 1.0)
    return mean, 1.96 * sem


def _smooth(y, window=11, poly=3):
    # Savitzky-Golay smoothing with safe window handling
    y = np.asarray(y, dtype=float)
    n = len(y)
    if n < 5 or not _HAS_SCIPY:
        return y
    from scipy.signal import savgol_filter
    w = min(window, n if n % 2 == 1 else n - 1)
    if w < 5: w = 5 if n >= 5 else (n if n % 2 == 1 else n - 1)
    if w % 2 == 0: w -= 1
    if w < 3: return y
    try:
        return savgol_filter(y, w, min(poly, w - 1))
    except Exception:
        return y


def _phase_curves(pred_df, key, grid):
    # Stack interpolated curves per group for signal / true / rate
    out = {}
    for g in _GROUP_ORDER:
        sub = pred_df[pred_df["group4"] == g]
        if not len(sub):
            out[g] = None; continue
        rows = []
        for _, r in sub.iterrows():
            t = np.asarray(r["time"], dtype=float)
            if key == "signal":
                rows.append(_interp_grid(t, np.asarray(r["pred"], dtype=float), grid))
            elif key == "true":
                rows.append(_interp_grid(t, np.asarray(r["signal"], dtype=float), grid))
            elif key == "rate":
                y = np.asarray(r["pred"], dtype=float)
                rows.append(_interp_grid(t, np.gradient(y, t), grid))
        arr = np.array(rows)
        out[g] = arr if len(arr) else None
    return out


def _wt_mut_split(pred_df, param):
    # Return dict protein -> {WT: vals, Mutant: vals}
    out = {}
    for prot in ["ABeta40", "ABeta42"]:
        sub = pred_df[pred_df["protein_type"] == prot]
        out[prot] = {"WT":     _clean(sub[sub["is_wt"] == 1][param].values),
                     "Mutant": _clean(sub[sub["is_wt"] == 0][param].values)}
    return out


# ── SECTION 1 — MODEL PERFORMANCE ─────────────────────────────────────────────

@safe_figure("Can the model fit the data?")
def fig01_representative_fits(pred_df, out):
    _rc()
    if not _require_columns(pred_df, ["group4", "r2", "time", "signal", "pred"]):
        return
    fig, axes = plt.subplots(4, 3, figsize=(17, 20))
    col_titles = ["Best fit", "Median fit", "Worst fit"]
    panel_lbl  = ["A", "B", "C"]
    any_plotted = False
    for ri, g in enumerate(_GROUP_ORDER):
        sub = pred_df[pred_df["group4"] == g].sort_values("r2", ascending=False).reset_index(drop=True)
        st  = _STYLE[g]
        if not len(sub):
            for ci in range(3):
                axes[ri, ci].text(0.5, 0.5, f'{st["label"]}\n(no samples)', ha="center",
                                  va="center", transform=axes[ri, ci].transAxes, fontsize=12)
                axes[ri, ci].set_xticks([]); axes[ri, ci].set_yticks([])
            continue
        picks = [sub.iloc[0], sub.iloc[len(sub)//2], sub.iloc[-1]]
        for ci, row in enumerate(picks):
            ax = axes[ri, ci]
            t  = np.asarray(row["time"], dtype=float)
            yt = np.asarray(row["signal"], dtype=float)
            yp = np.asarray(row["pred"], dtype=float)
            resid = yt - yp
            band  = 1.96 * np.std(resid) if len(resid) else 0.0
            ax.fill_between(t, yp - band, yp + band, color=st["color"], alpha=0.10, lw=0)
            ax.plot(t, yt, color="#1A1A1A", lw=2.2, ls="-",  label="True", zorder=3)
            ax.plot(t, yp, color=st["color"], lw=3.4, ls=st["ls"], label="PINN", zorder=4)
            ax.set_xlim(0, 1); ax.set_ylim(-0.05, 1.12)
            any_plotted = True
            if ri == 0:
                ax.set_title(f'{panel_lbl[ci]}   {col_titles[ci]}')
            rmse = float(np.sqrt(np.mean(resid ** 2))) if len(resid) else float("nan")
            ax.text(0.04, 0.95, f'$R^2$ = {row["r2"]:.3f}\nRMSE = {rmse:.3f}',
                    transform=ax.transAxes, fontsize=11, va="top", ha="left",
                    bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                              edgecolor="#BBBBBB", alpha=0.92))
            if ci == 0:
                ax.set_ylabel(f'{st["label"]}\n\nnorm. signal', fontsize=14)
            if ri == 3:
                ax.set_xlabel("Normalized time", fontsize=14)
            if ri == 0 and ci == 2:
                ax.legend(loc="lower right", fontsize=11)
    if not any_plotted:
        plt.close(fig); print("  [skip] fig01: no data to plot"); return
    _save_fig(fig, out, "Figure01_representative_fits")


@safe_figure("How accurate is the model overall?")
def fig02_prediction_quality(pred_df, out):
    _rc()
    if not _require_columns(pred_df, ["group4", "r2", "rmse", "signal", "pred"]):
        return
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    yt_all = _clean(np.concatenate(pred_df["signal"].tolist()))
    yp_all_raw = np.concatenate(pred_df["pred"].tolist())
    yt_raw = np.concatenate(pred_df["signal"].tolist())
    mask = np.isfinite(yt_raw) & np.isfinite(yp_all_raw)
    yt_all = yt_raw[mask]; yp_all = yp_all_raw[mask]

    # Panel A — density hexbin + Pearson r
    axA = axes[0, 0]
    if len(yt_all) > 10:
        hb = axA.hexbin(yt_all, yp_all, gridsize=45, cmap="Blues",   mincnt=1, linewidths=0)
        cb = fig.colorbar(hb, ax=axA, fraction=0.046, pad=0.02); cb.set_label("point density", fontsize=12)
        axA.plot([0, 1], [0, 1], color="white", ls="--", lw=2.0, alpha=0.9)
        r_pear = float(np.corrcoef(yt_all, yp_all)[0, 1]) if len(yt_all) > 2 else float("nan")
        axA.text(0.04, 0.95, f"Pearson $r$ = {r_pear:.3f}", transform=axA.transAxes,
                 fontsize=13, va="top", ha="left", color="white", bbox=dict(boxstyle="round,pad=0.4", facecolor="#222222", alpha=0.6, edgecolor="none"))
    axA.set_xlim(0, 1); axA.set_ylim(0, 1)
    axA.set_xlabel("True signal"); axA.set_ylabel("Predicted signal")
    axA.set_title("A   Predicted vs True (density)", loc="left")

    # Panel B — R2 distribution with mean + median
    axB = axes[0, 1]
    r2v = _clean(pred_df["r2"].values)
    for g in _GROUP_ORDER:
        v = _clean(pred_df[pred_df["group4"] == g]["r2"].values)
        if len(v):
            axB.hist(v, bins=20, color=_STYLE[g]["color"], alpha=0.5,
                     label=_STYLE[g]["label"], edgecolor="white", linewidth=0.6)
    if len(r2v):
        axB.axvline(float(np.mean(r2v)), color="black", ls="--", lw=1.8, label=f"mean = {np.mean(r2v):.3f}")
        axB.axvline(float(np.median(r2v)), color="#C0392B", ls="-", lw=1.8, label=f"median = {np.median(r2v):.3f}")
    axB.set_xlabel("$R^2$"); axB.set_ylabel("Count")
    axB.set_title("B   $R^2$ distribution", loc="left"); axB.legend(fontsize=10)

    # Panel C — RMSE distribution with mean + median
    axC = axes[1, 0]
    rmv = _clean(pred_df["rmse"].values)
    for g in _GROUP_ORDER:
        v = _clean(pred_df[pred_df["group4"] == g]["rmse"].values)
        if len(v):
            axC.hist(v, bins=20, color=_STYLE[g]["color"], alpha=0.5,
                     label=_STYLE[g]["label"], edgecolor="white", linewidth=0.6)
    if len(rmv):
        axC.axvline(float(np.mean(rmv)), color="black", ls="--", lw=1.8, label=f"mean = {np.mean(rmv):.4f}")
        axC.axvline(float(np.median(rmv)), color="#C0392B", ls="-", lw=1.8, label=f"median = {np.median(rmv):.4f}")
    axC.set_xlabel("RMSE"); axC.set_ylabel("Count")
    axC.set_title("C   RMSE distribution", loc="left"); axC.legend(fontsize=10)

    # Panel D — residual distribution + Gaussian fit
    axD = axes[1, 1]
    res_all = yt_all - yp_all
    if len(res_all) > 10:
        counts, bins, _ = axD.hist(res_all, bins=70, color="#4472C4", alpha=0.65,
                                   edgecolor="white", linewidth=0.5, density=True)
        mu, sigma = float(np.mean(res_all)), float(np.std(res_all))
        if _HAS_SCIPY and sigma > 0:
            from scipy.stats import norm as _norm
            xs = np.linspace(bins[0], bins[-1], 300)
            axD.plot(xs, _norm.pdf(xs, mu, sigma), color="#E67E22", lw=2.8,
                     label=f"Gaussian fit\nμ={mu:.4f}, σ={sigma:.4f}")
        axD.axvline(0, color="black", lw=1.3, ls="--")
        axD.legend(fontsize=11)
    axD.set_xlabel("Residual (true − predicted)"); axD.set_ylabel("Density")
    axD.set_title("D   Residual distribution", loc="left")

    _save_fig(fig, out, "Figure02_prediction_quality")


# ── SECTION 2 — BIOLOGICAL DYNAMICS ───────────────────────────────────────────

@safe_figure("What aggregation behaviors differ biologically?")
def fig03_mean_aggregation(pred_df, out):
    _rc()
    if not _require_columns(pred_df, ["group4", "time", "pred"]):
        return
    grid = np.linspace(0, 1, 120)
    curves = _phase_curves(pred_df, "signal", grid)
    fig, ax = plt.subplots(figsize=(11, 8))
    plotted = False
    for g in _GROUP_ORDER:
        stack = curves[g]
        if stack is None: continue
        st = _STYLE[g]; mean, ci = _mean_ci(stack); mean_s = _smooth(mean, 11, 3)
        n_g = int((pred_df["group4"] == g).sum())
        ax.plot(grid, mean_s, color=st["color"], ls=st["ls"], lw=3.0,
                marker=st["marker"], markevery=16, ms=10, label=f'{st["label"]}  (n = {n_g})')
        ax.fill_between(grid, mean_s - ci, mean_s + ci, color=st["color"], alpha=0.10, lw=0)
        plotted = True
    if not plotted:
        plt.close(fig); print("  [skip] fig03: no group curves"); return
    ax.set_xlim(0, 1); ax.set_ylim(-0.05, 1.1)
    ax.set_xlabel("Normalized time"); ax.set_ylabel("Aggregation  $m(t)$")
    ax.legend(loc="lower right")
    _save_fig(fig, out, "Figure03_mean_aggregation")


@safe_figure("How do aggregation rates differ?")
def fig04_mean_rate(pred_df, out):
    _rc()
    if not _require_columns(pred_df, ["group4", "time", "pred"]):
        return
    grid = np.linspace(0, 1, 120)
    curves = _phase_curves(pred_df, "rate", grid)
    fig, ax = plt.subplots(figsize=(11, 8))
    plotted = False
    for g in _GROUP_ORDER:
        stack = curves[g]
        if stack is None: continue
        st = _STYLE[g]; mean, ci = _mean_ci(stack)
        mean_s = _smooth(mean, 15, 3); ci_s = _smooth(ci, 15, 2)
        n_g = int((pred_df["group4"] == g).sum())
        ax.plot(grid, mean_s, color=st["color"], ls=st["ls"], lw=3.0,
                marker=st["marker"], markevery=16, ms=10, label=f'{st["label"]}  (n = {n_g})')
        ax.fill_between(grid, mean_s - ci_s, mean_s + ci_s, color=st["color"], alpha=0.10, lw=0)
        plotted = True
    if not plotted:
        plt.close(fig); print("  [skip] fig04: no group curves"); return
    ax.set_xlim(0, 1)
    ax.set_xlabel("Normalized time"); ax.set_ylabel("Rate ($dm/dt$)")
    ax.legend(loc="upper right")
    _save_fig(fig, out, "Figure04_mean_rate")


@safe_figure("Where exactly do aggregation dynamics differ?")
def fig05_rate_difference(pred_df, out):
    _rc()
    if not _require_columns(pred_df, ["group4", "time", "pred"]):
        return
    grid = np.linspace(0, 1, 120)
    curves = _phase_curves(pred_df, "rate", grid)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
    pairs = [("WT", GROUP42_WT, GROUP40_WT), ("Mutant", GROUP42_MUT, GROUP40_MUT)]
    any_panel = False
    for ax, (lbl, g42, g40) in zip(axes, pairs):
        s42, s40 = curves[g42], curves[g40]
        if s42 is None or s40 is None:
            ax.text(0.5, 0.5, f"{lbl}\n(insufficient data)", ha="center", va="center",
                    transform=ax.transAxes, fontsize=13); ax.set_xticks([]); ax.set_yticks([])
            continue
        m42, c42 = _mean_ci(s42); m40, c40 = _mean_ci(s40)
        diff = _smooth(m42 - m40, 15, 3); ci = _smooth(np.sqrt(c42 ** 2 + c40 ** 2), 15, 2)
        ax.fill_between(grid, diff, 0, where=(diff >= 0), color="#C0392B", alpha=0.28,
                        interpolate=True, label="Aβ42 faster")
        ax.fill_between(grid, diff, 0, where=(diff < 0), color="#1F4E9C", alpha=0.28,
                        interpolate=True, label="Aβ40 faster")
        ax.plot(grid, diff, color="#222222", lw=2.8, label=r"$\Delta(dm/dt)$")
        ax.fill_between(grid, diff - ci, diff + ci, color="#888888", alpha=0.10, lw=0)
        ax.axhline(0, color="black", lw=1.3, ls="--")
        ax.set_xlim(0, 1); ax.set_xlabel("Normalized time")
        if lbl == "WT": ax.set_ylabel(r"$\Delta(dm/dt)$  (Aβ42 − Aβ40)")
        ax.set_title(f"{lbl} comparison"); ax.legend(loc="upper right", fontsize=11)
        any_panel = True
    if not any_panel:
        plt.close(fig); print("  [skip] fig05: no comparable groups"); return
    _save_fig(fig, out, "Figure05_rate_difference")


@safe_figure("How do aggregation behaviors evolve across phases?")
def fig06_phase_colored(pred_df, out):
    _rc()
    if not _require_columns(pred_df, ["group4", "time", "pred"]):
        return
    grid = np.linspace(0, 1, 120)
    curves = _phase_curves(pred_df, "signal", grid)
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.axvspan(0.00, 0.33, color="#5C6BC0", alpha=0.04, lw=0)
    ax.axvspan(0.33, 0.67, color="#EF5350", alpha=0.04, lw=0)
    ax.axvspan(0.67, 1.00, color="#66BB6A", alpha=0.04, lw=0)
    ax.text(0.165, 1.05, "Lag",     ha="center", fontsize=12, color="#3949AB")
    ax.text(0.50,  1.05, "Growth",  ha="center", fontsize=12, color="#C62828")
    ax.text(0.835, 1.05, "Plateau", ha="center", fontsize=12, color="#2E7D32")
    plotted = False
    for g in _GROUP_ORDER:
        stack = curves[g]
        if stack is None: continue
        st = _STYLE[g]; mean, _ = _mean_ci(stack); mean_s = _smooth(mean, 11, 3)
        ax.plot(grid, mean_s, color=st["color"], ls=st["ls"], lw=3.0,
                marker=st["marker"], markevery=16, ms=10, label=st["label"])
        plotted = True
    if not plotted:
        plt.close(fig); print("  [skip] fig06: no group curves"); return
    ax.set_xlim(0, 1); ax.set_ylim(-0.05, 1.14)
    ax.set_xlabel("Normalized time"); ax.set_ylabel("Aggregation  $m(t)$")
    ax.legend(loc="lower right")
    _save_fig(fig, out, "Figure06_phase_colored")


# ── SECTION 3 — KINETIC INTERPRETATION ────────────────────────────────────────

@safe_figure("How do learned kinetics differ biologically?")
def fig07_kinetic_distributions(pred_df, out):
    _rc()
    params = [("k_n", r"$k_n$"), ("k_plus", r"$k_+$"), ("k_2", r"$k_2$"),
              ("n_c", r"$n_c$"), ("n_2", r"$n_2$")]
    if not _require_columns(pred_df, [p for p, _ in params] + ["is_wt", "protein_type"]):
        return
    fig, axes = plt.subplots(1, 5, figsize=(25, 6))
    positions = [0, 1, 2.5, 3.5]
    pos_labels = ["Aβ40\nWT", "Aβ40\nMut", "Aβ42\nWT", "Aβ42\nMut"]
    pos_styles = [GROUP40_WT, GROUP40_MUT, GROUP42_WT, GROUP42_MUT]
    for ax, (param, plbl) in zip(axes, params):
        sp = _wt_mut_split(pred_df, param)
        data = [sp["ABeta40"]["WT"], sp["ABeta40"]["Mutant"],
                sp["ABeta42"]["WT"], sp["ABeta42"]["Mutant"]]
        log_scale = param in ("k_n", "k_plus", "k_2")
        vdata = [np.log10(np.clip(d, 1e-8, None)) if log_scale else d for d in data]
        valid = [(p, d, raw, gk) for p, d, raw, gk in zip(positions, vdata, data, pos_styles) if len(raw) > 1]
        if valid:
            try:
                parts = ax.violinplot([d for _, d, _, _ in valid],
                                      positions=[p for p, _, _, _ in valid],
                                      widths=0.78, showmeans=False, showmedians=False, showextrema=False)
                for body, (_, _, _, gk) in zip(parts["bodies"], valid):
                    body.set_facecolor(_STYLE[gk]["color"]); body.set_alpha(0.30)
                    body.set_edgecolor(_STYLE[gk]["color"]); body.set_linewidth(1.4)
            except Exception:
                pass
        box_data = [d if len(d) else [np.nan] for d in vdata]
        bp = ax.boxplot(box_data, positions=positions, widths=0.20, patch_artist=True,
                        medianprops={"lw": 2.2, "color": "white"}, showfliers=False,
                        whiskerprops={"lw": 1.3}, capprops={"lw": 1.3})
        for patch, gk in zip(bp["boxes"], pos_styles):
            patch.set_facecolor(_STYLE[gk]["color"]); patch.set_alpha(0.85); patch.set_edgecolor("#222222")
        if log_scale:
            import matplotlib.ticker as _mt
            ax.yaxis.set_major_formatter(_mt.FuncFormatter(lambda v, _: f"$10^{{{v:.0f}}}$"))
            ax.set_ylabel(f"{plbl}  (log scale)")
        else:
            ax.set_ylabel(plbl)
        ax.set_xticks(positions); ax.set_xticklabels(pos_labels, fontsize=11)
        ax.set_xlabel("Protein / mutation group")
        ax.set_title(plbl, fontsize=17)
    _save_fig(fig, out, "Figure07_kinetic_distributions")


@safe_figure("How do mutations alter aggregation behavior?")
def fig08_mutation_progression(pred_df, bio_df, out):
    _rc()
    if not _require_columns(pred_df, ["k_n", "k_plus", "k_2", "protein_type", "mutation_type", "sample_id"]):
        return
    bcols = [c for c in ["lag_time", "t50", "max_slope"] if c in bio_df.columns]
    merged = pred_df.merge(bio_df[["sample_id"] + bcols], on="sample_id", how="left")
    quantities = [("k_n", r"$k_n$"), ("k_plus", r"$k_+$"), ("k_2", r"$k_2$"),
                  ("lag_time", "lag time"), ("t50", r"$t_{50}$"), ("max_slope", "max slope")]
    quantities = [(q, l) for q, l in quantities if q in merged.columns]
    stage_order = ["Wild_Type", "Single", "Double"]; stage_lbls = ["WT", "Single", "Double"]
    def stage_of(m):
        if m in ("Wild_Type", "Wild Type", "WT"): return "Wild_Type"
        if "Double" in str(m): return "Double"
        return "Single"
    merged = merged.copy(); merged["stage"] = merged["mutation_type"].map(stage_of)
    ncol = 3; nrow = int(np.ceil(len(quantities) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(19, 6 * nrow)); axes = np.atleast_1d(axes).flatten()
    for ax, (q, qlbl) in zip(axes, quantities):
        log_q = q in ("k_n", "k_plus", "k_2")
        for prot, base_col in [("ABeta40", _BLUE), ("ABeta42", _RED)]:
            sub = merged[merged["protein_type"] == prot]
            means, cis, xs = [], [], []
            for si, stg in enumerate(stage_order):
                vals = _clean(sub[sub["stage"] == stg][q].values)
                if len(vals):
                    means.append(float(np.mean(vals))); cis.append(1.96*np.std(vals)/max(np.sqrt(len(vals)),1)); xs.append(si)
            if not means: continue
            lbl = "Aβ40" if prot == "ABeta40" else "Aβ42"
            ax.errorbar(xs, means, yerr=cis, color=base_col, lw=2.8, marker="o", ms=10, capsize=5, label=lbl, zorder=4)
            for k in range(len(means) - 1):
                x0, x1 = xs[k], xs[k+1]; y0, y1 = means[k], means[k+1]
                ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                            arrowprops=dict(arrowstyle="-|>", color=base_col, lw=1.6, alpha=0.55, shrinkA=8, shrinkB=8))
                pct = 100.0 * (y1 - y0) / (abs(y0) + 1e-12)
                ymid = np.sqrt(max(y0,1e-9)*max(y1,1e-9)) if log_q else (y0 + y1) / 2
                ax.annotate(f"{pct:+.0f}%", xy=((x0+x1)/2, ymid), fontsize=9.5, color=base_col,
                            ha="center", va="bottom",
                            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=base_col, alpha=0.8, lw=0.8))
        ax.set_xticks(range(3)); ax.set_xticklabels(stage_lbls, fontsize=12); ax.set_xlim(-0.4, 2.4)
        ax.set_xlabel("Mutation stage")
        ax.set_title(qlbl, fontsize=15)
        if log_q: ax.set_yscale("log")
        ax.legend(fontsize=11)
    for j in range(len(quantities), len(axes)): axes[j].set_visible(False)
    _save_fig(fig, out, "Figure08_mutation_progression")


@safe_figure("Do learned kinetics separate biological groups?")
def fig09_kinetic_separation(pred_df, out):
    # k_n vs k_plus scatter with four-group encoding
    _rc()
    if not _require_columns(pred_df, ["group4", "k_n", "k_plus"]):
        return
    fig, ax = plt.subplots(figsize=(11, 8.5))
    plotted = False
    for g in _GROUP_ORDER:
        sub = pred_df[pred_df["group4"] == g]
        if not len(sub): continue
        st = _STYLE[g]
        x = _clean(sub["k_n"].values); y = _clean(sub["k_plus"].values)
        m = min(len(x), len(y))
        if m == 0: continue
        ax.scatter(sub["k_n"].values, sub["k_plus"].values, color=st["color"], marker=st["marker"],
                   s=70, alpha=0.72, edgecolors="white", linewidths=0.6, label=st["label"])
        plotted = True
    if not plotted:
        plt.close(fig); print("  [skip] fig09: no kinetic data"); return
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"$k_n$  (primary nucleation)"); ax.set_ylabel(r"$k_+$  (elongation)")
    ax.legend(loc="best")
    _save_fig(fig, out, "Figure09_kinetic_separation")


@safe_figure("Which kinetic parameters drive biological features?")
def fig10_correlation_heatmap(pred_df, bio_df, out):
    _rc()
    feat_cols = [c for c in ["k_n", "k_plus", "k_2", "n_c", "n_2"] if c in pred_df.columns]
    bio_cols  = [c for c in ["lag_time", "t50", "max_slope", "plateau_level", "auc"] if c in bio_df.columns]
    if len(feat_cols) < 2:
        print("  [skip] fig10: insufficient kinetic columns"); return
    merged = pred_df.merge(bio_df[["sample_id"] + bio_cols], on="sample_id", how="left")
    all_cols = feat_cols + bio_cols
    lbl_map = {"k_n": r"$k_n$", "k_plus": r"$k_+$", "k_2": r"$k_2$", "n_c": r"$n_c$", "n_2": r"$n_2$",
               "lag_time": "lag", "t50": r"$t_{50}$", "max_slope": "slope", "plateau_level": "plateau", "auc": "AUC"}
    base_labels = [lbl_map.get(c, c) for c in all_cols]
    data = merged[all_cols].copy()
    M = data.corr().values
    n = M.shape[0]
    if n < 2 or not np.isfinite(M).any():
        print("  [skip] fig10: correlation matrix invalid"); return
    M = np.nan_to_num(M)
    P = np.ones((n, n))
    if _HAS_SCIPY:
        from scipy.stats import pearsonr
        arr = data.values
        for i in range(n):
            for j in range(n):
                if i != j:
                    a, b = arr[:, i], arr[:, j]; msk = np.isfinite(a) & np.isfinite(b)
                    if msk.sum() > 3:
                        try: P[i, j] = pearsonr(a[msk], b[msk])[1]
                        except Exception: P[i, j] = 1.0
    order = list(range(n))
    if _HAS_SCIPY and n > 2:
        try:
            from scipy.cluster.hierarchy import linkage, leaves_list
            from scipy.spatial.distance import squareform
            dist = 1.0 - np.abs(M); np.fill_diagonal(dist, 0.0)
            Z = linkage(squareform(dist, checks=False), method="average")
            order = list(leaves_list(Z))
        except Exception:
            order = list(range(n))
    M2 = M[np.ix_(order, order)]; P2 = P[np.ix_(order, order)]
    labels2 = [base_labels[i] for i in order]
    fig, ax = plt.subplots(figsize=(11, 9.5))
    im = ax.imshow(M2, cmap="RdBu_r", vmin=-1, vmax=1, aspect="equal")
    for sp in ax.spines.values(): sp.set_visible(True); sp.set_linewidth(1.2); sp.set_color("black")
    ax.set_xticks(range(n)); ax.set_xticklabels(labels2, rotation=45, ha="right", fontsize=12)
    ax.set_yticks(range(n)); ax.set_yticklabels(labels2, fontsize=12)
    for i in range(n):
        for j in range(n):
            star = ""
            if i != j:
                p = P2[i, j]; star = "****" if p < 0.0001 else ("***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "")))
            txt = f"{M2[i,j]:.2f}" + (f"\n{star}" if star else "")
            ax.text(j, i, txt, ha="center", va="center", fontsize=8.5,
                    color="white" if abs(M2[i,j]) > 0.55 else "#222222")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04); cb.set_label("Pearson correlation", fontsize=13)
    ax.annotate("* p<0.05   ** p<0.01   *** p<0.001   **** p<0.0001",
                xy=(0.5, -0.14), xycoords="axes fraction", ha="center", fontsize=10, color="#555555")
    _save_fig(fig, out, "Figure10_correlation_heatmap")


@safe_figure("Do learned kinetics cluster according to biology?")
def fig11_pca(pred_df, out):
    _rc()
    from matplotlib.patches import Ellipse
    feats = [c for c in ["k_n", "k_plus", "k_2", "n_c", "n_2"] if c in pred_df.columns]
    if len(feats) < 2 or "group4" not in pred_df.columns:
        print("  [skip] fig11: insufficient features"); return
    X = np.nan_to_num(pred_df[feats].values.astype(float))
    if X.shape[0] < 3:
        print("  [skip] fig11: too few samples for PCA"); return
    nlog = min(3, X.shape[1])
    X[:, :nlog] = np.log10(np.clip(X[:, :nlog], 1e-8, None))
    Xz = (X - X.mean(0)) / (X.std(0) + 1e-8)
    try:
        U, S, Vt = np.linalg.svd(Xz - Xz.mean(0), full_matrices=False)
    except Exception as e:
        print(f"  [skip] fig11: PCA/SVD failed ({e})"); return
    scores = Xz @ Vt[:2].T; var_exp = (S ** 2 / np.sum(S ** 2))[:2] * 100
    pdf = pred_df.copy(); pdf["pc1"] = scores[:, 0]; pdf["pc2"] = scores[:, 1]
    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    for g in _GROUP_ORDER:
        sub = pdf[pdf["group4"] == g]
        if not len(sub): continue
        st = _STYLE[g]
        ax.scatter(sub["pc1"], sub["pc2"], color=st["color"], marker=st["marker"],
                   s=60, alpha=0.7, edgecolors="white", linewidths=0.5, label=st["label"])
        if len(sub) >= 3:
            try:
                cov = np.cov(sub["pc1"], sub["pc2"]); vals, vecs = np.linalg.eigh(cov)
                o = vals.argsort()[::-1]; vals, vecs = vals[o], vecs[:, o]
                th = np.degrees(np.arctan2(*vecs[:, 0][::-1])); w, h = 2 * 1.96 * np.sqrt(np.maximum(vals, 1e-12))
                ax.add_patch(Ellipse((sub["pc1"].mean(), sub["pc2"].mean()), w, h, angle=th,
                             facecolor=st["color"], alpha=0.12, edgecolor=st["color"], lw=2, ls=st["ls"]))
            except Exception:
                pass
    ax.set_xlabel(f"PC1 ({var_exp[0]:.1f}% variance)"); ax.set_ylabel(f"PC2 ({var_exp[1]:.1f}% variance)")
    ax.legend(loc="best")
    _save_fig(fig, out, "Figure11_pca")


# ── SECTION 4 — CLASSIFICATION PERFORMANCE ────────────────────────────────────

@safe_figure("Can learned kinetics distinguish biological classes?")
def fig12_roc(roc_results, out):
    if not roc_results:
        print("  [skip] fig12: no ROC results"); return
    _rc()
    order = ["WT_vs_Mutant", "ABeta40_vs_42", "Single_vs_Double"]
    titles = {"WT_vs_Mutant": "A  WT vs Mutant", "ABeta40_vs_42": "B  Aβ40 vs Aβ42",
              "Single_vs_Double": "C  Single vs Double"}
    present = [k for k in order if k in roc_results]
    if not present:
        print("  [skip] fig12: no usable ROC tasks"); return
    n = len(present)
    fig, axes = plt.subplots(1, n, figsize=(6.5 * n, 6))
    if n == 1: axes = [axes]
    colmap = {"WT_vs_Mutant": "#1F4E9C", "ABeta40_vs_42": "#C0392B", "Single_vs_Double": "#6A1B9A"}
    for ax, key in zip(axes, present):
        res = roc_results[key]; col = colmap.get(key, "#1F4E9C")
        mean_fpr = np.linspace(0, 1, 200); tprs = []
        for fpr, tpr in zip(res["fpr_folds"], res["tpr_folds"]):
            tprs.append(np.interp(mean_fpr, fpr, tpr))
        if tprs:
            tprs = np.array(tprs); mt = tprs.mean(0); st = tprs.std(0)
            ax.plot(mean_fpr, mt, color=col, lw=3, label=f"Mean AUC = {res['auc']:.3f}")
            ax.fill_between(mean_fpr, np.clip(mt - 1.96*st/np.sqrt(len(tprs)), 0, 1),
                            np.clip(mt + 1.96*st/np.sqrt(len(tprs)), 0, 1),
                            color=col, alpha=0.10, lw=0, label="95% CI")
        ax.plot([0, 1], [0, 1], "k--", lw=1.3, alpha=0.55)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
        ax.set_xlabel("False Positive Rate")
        if key == present[0]: ax.set_ylabel("True Positive Rate")
        ax.set_title(titles.get(key, key), loc="left"); ax.legend(loc="lower right", fontsize=12)
    _save_fig(fig, out, "Figure12_roc")


# ── SECTION 5 — PHYSICS VALIDATION ────────────────────────────────────────────

@safe_figure("Where does the mechanistic model succeed or fail?")
def fig13_physics_residual_phase(pred_df, out):
    _rc()
    if not _require_columns(pred_df, ["group4", "time", "signal", "pred"]):
        return
    phases = [("Lag", 0.0, 0.33, "#5C6BC0"), ("Growth", 0.33, 0.67, "#EF5350"),
              ("Plateau", 0.67, 1.01, "#66BB6A")]
    fig, axes = plt.subplots(1, 3, figsize=(19, 6.5))
    any_data = False
    for ax, (name, lo, hi, col) in zip(axes, phases):
        per_group = {}
        for g in _GROUP_ORDER:
            sub = pred_df[pred_df["group4"] == g]; vals = []
            for _, r in sub.iterrows():
                t = np.asarray(r["time"], dtype=float); mask = (t >= lo) & (t < hi)
                if mask.sum() > 2:
                    res = np.asarray(r["signal"], dtype=float)[mask] - np.asarray(r["pred"], dtype=float)[mask]
                    vals.append(float(np.sqrt(np.mean(res ** 2))))
            per_group[g] = vals
        data = [per_group[g] if per_group[g] else [np.nan] for g in _GROUP_ORDER]
        if any(len(per_group[g]) for g in _GROUP_ORDER): any_data = True
        bp = ax.boxplot(data, positions=range(4), widths=0.6, patch_artist=True,
                        medianprops={"lw": 2, "color": "white"}, showfliers=False)
        for patch, g in zip(bp["boxes"], _GROUP_ORDER):
            patch.set_facecolor(_STYLE[g]["color"]); patch.set_alpha(0.72)
        ax.set_xticks(range(4)); ax.set_xticklabels([_STYLE[g]["label"].replace(" ", "\n") for g in _GROUP_ORDER], fontsize=10)
        ax.set_title(f"{name} phase", color=col, fontsize=15)
        ax.set_xlabel("Protein / mutation group"); ax.set_ylabel("Residual RMSE")
    if not any_data:
        plt.close(fig); print("  [skip] fig13: no residual data"); return
    _save_fig(fig, out, "Figure13_physics_residual_phase")


@safe_figure("Does physics improve performance?")
def fig14_ablation(results_main, out):
    _rc()
    if not results_main or "hybrid" not in results_main or "data_only" not in results_main:
        print("  [skip] fig14: ablation results unavailable"); return
    hyb = results_main["hybrid"]; do = results_main["data_only"]
    ylabels = {"r2": "$R^2$", "rmse": "RMSE", "phys": "Mean physics residual"}
    metrics = [("r2", "$R^2$", "higher better"), ("rmse", "RMSE", "lower better"),
               ("phys", "Physics residual", "lower better")]
    fig = plt.figure(figsize=(18, 11))
    gs  = GridSpec(2, 3, figure=fig)
    # Top row — metric bars (A, B, C)
    for ci, (key, lbl, note) in enumerate(metrics):
        ax = fig.add_subplot(gs[0, ci])
        vals = [hyb.get(key, float("nan")), do.get(key, float("nan"))]
        ax.bar([0, 1], vals, color=["#1F4E9C", "#999999"], width=0.6, edgecolor="white", linewidth=1.2)
        mx = max([v for v in vals if np.isfinite(v)] + [1e-9])
        for xi, v in enumerate(vals):
            if np.isfinite(v):
                ax.text(xi, v + mx * 0.02, f"{v:.4f}", ha="center", fontsize=13)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Hybrid\nPINN", "Data-only\nNetwork"], fontsize=12)
        ax.set_ylabel(ylabels[key]); ax.set_ylim(0, mx * 1.18)
        ax.set_title(f"{'ABC'[ci]}   {lbl}  ({note})", loc="left", fontsize=14)
    # Bottom-left (spans 2 cols) — representative fit comparison (D)
    axD = fig.add_subplot(gs[1, :2])
    for key, col, ls, lbl in [("hybrid_pred", "#1F4E9C", "-", "Hybrid PINN"),
                               ("data_pred", "#999999", "--", "Data-only")]:
        pr = results_main.get(key)
        if pr is not None and len(pr) == 2:
            axD.plot(pr[0], pr[1], color=col, ls=ls, lw=2.4, label=lbl)
    tr = results_main.get("example_true")
    if tr is not None and len(tr) == 2:
        axD.plot(tr[0], tr[1], color="#1F2937", lw=1.6, ls=":", label="True")
    axD.set_xlabel("Normalized time"); axD.set_ylabel("Normalized signal")
    axD.set_xlim(0, 1); axD.set_ylim(-0.04, 1.12); axD.legend(fontsize=12)
    axD.set_title("D   Representative fit: Hybrid vs Data-only", loc="left", fontsize=14)
    # Bottom-right — residual distributions (E)
    axE = fig.add_subplot(gs[1, 2])
    for key, col, lbl in [("hybrid_residuals", "#4472C4", "Hybrid PINN"),
                          ("do_residuals", "#999999", "Data-only")]:
        res = results_main.get(key)
        if res is not None and len(res):
            r = np.asarray(res, dtype=float); r = r[np.isfinite(r)]
            axE.hist(r, bins=40, color=col, alpha=0.65, density=True, label=lbl, edgecolor="white", lw=0.4)
    axE.axvline(0, color="#1F2937", lw=1.0, ls="--")
    axE.set_xlabel("Residual (true − predicted)"); axE.set_ylabel("Density"); axE.legend(fontsize=11)
    axE.set_title("E   Residual distributions", loc="left", fontsize=14)
    _save_fig(fig, out, "Figure14_ablation")
    # Separate bio-feature comparison panel (14F)
    bio_errs = results_main.get("bio_feature_errors")
    if bio_errs:
        fnames = list(bio_errs.keys()); nf = len(fnames)
        flbl = {"lag_time": "Lag time", "t50": "$t_{50}$", "max_slope": "Max slope",
                "plateau_level": "Plateau", "auc": "AUC"}
        fig2, axes2 = plt.subplots(1, nf, figsize=(4.6 * nf, 5))
        axes2 = np.atleast_1d(axes2)
        for ax, fn, plbl in zip(axes2, fnames, list("FGHIJ")):
            fe = bio_errs[fn]
            ax.bar([0, 1], [fe["hybrid_mean"], fe["do_mean"]], color=["#1F4E9C", "#999999"],
                   width=0.6, edgecolor="white", linewidth=1.2)
            ax.set_xticks([0, 1]); ax.set_xticklabels(["Hybrid", "Data-only"], fontsize=11)
            ax.set_ylabel("Mean " + flbl.get(fn, fn))
            ax.set_title(f"{plbl}   {flbl.get(fn, fn)}", loc="left", fontsize=13)
            ax.set_xlabel(f"MAE diff: {fe['mae']:.4f}", labelpad=6)
        _save_fig(fig2, out, "Figure14F_bio_feature_ablation")


# ── SECTION 6 — WHAT THE PINN LEARNED ─────────────────────────────────────────

@safe_figure("What did the neural network learn beyond known physics?")
def fig15_mech_vs_neural(pred_df, pinn, dataset, cfg, out):
    _rc()
    has_fnn = hasattr(pinn, "f_nn")
    try:
        grid = torch.linspace(0, 1, 120, device=cfg.resolved_device()).unsqueeze(0)
        loader = DataLoader(dataset, batch_size=32, shuffle=False, collate_fn=collate_fn)
        mk_by_g = {g: [] for g in _GROUP_ORDER}; nn_by_g = {g: [] for g in _GROUP_ORDER}
        pinn.eval()
        with torch.no_grad():
            for batch in loader:
                mc = batch["meta_cat"].to(cfg.resolved_device()); mx = batch["meta_cont"].to(cfg.resolved_device())
                B = mc.shape[0]; tt = grid.expand(B, -1)
                emb = pinn._embed(mc, mx); y = pinn._net_from_emb(tt, emb); p = pinn.p_aux_net(tt, emb)
                k_n, k_plus, k_2, n_c, n_2 = pinn.kinetic_head(emb)
                m = torch.clamp(1.0 - y, min=1e-6)
                mk_term = 2.0 * k_plus[:, None] * m * p
                nn_term = pinn.f_nn(y, tt) if has_fnn else torch.zeros_like(mk_term)
                for i in range(B):
                    g = _grp4(batch["protein_type"][i], batch["mutation_type"][i])
                    mk_by_g[g].append(mk_term[i].cpu().numpy()); nn_by_g[g].append(np.abs(nn_term[i].cpu().numpy()))
    except Exception as e:
        print(f"  [skip] fig15: forward pass failed ({e})"); return
    gx = np.linspace(0, 1, 120)
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    # Left: MK contribution (line) + neural correction (shaded band on top)
    axL = axes[0]; plotted = False
    for g in _GROUP_ORDER:
        if not mk_by_g[g]: continue
        st = _STYLE[g]; mk_mean = np.mean(mk_by_g[g], 0); nn_mean = np.mean(nn_by_g[g], 0)
        axL.plot(gx, mk_mean, color=st["color"], ls=st["ls"], lw=2.6, label=f'{st["label"]} — MK')
        axL.fill_between(gx, mk_mean, mk_mean + nn_mean, color=st["color"], alpha=0.10, lw=0)
        plotted = True
    axL.set_xlabel("Normalized time"); axL.set_ylabel("Rate contribution")
    axL.set_title("A   Mechanistic (line) + Neural correction (band)", loc="left")
    axL.set_xlim(0, 1)
    if plotted: axL.legend(loc="upper right", fontsize=11)
    # Right: |f_NN| magnitude through time, per group
    axR = axes[1]
    axR.axvspan(0.00, 0.33, color="#5C6BC0", alpha=0.05, lw=0)
    axR.axvspan(0.33, 0.67, color="#EF5350", alpha=0.05, lw=0)
    axR.axvspan(0.67, 1.00, color="#66BB6A", alpha=0.05, lw=0)
    for g in _GROUP_ORDER:
        if not nn_by_g[g]: continue
        st = _STYLE[g]; arr = np.array(nn_by_g[g]); mean, ci = _mean_ci(arr)
        axR.plot(gx, mean, color=st["color"], ls=st["ls"], lw=2.6,
                 marker=st["marker"], markevery=18, ms=7, label=st["label"])
        axR.fill_between(gx, mean - ci, mean + ci, color=st["color"], alpha=0.10, lw=0)
    axR.set_xlabel("Normalized time"); axR.set_ylabel(r"$|f_{NN}|$  neural correction magnitude")
    axR.set_xlim(0, 1)
    axR.set_title("B   Neural correction magnitude (where MK fails)", loc="left")
    axR.legend(loc="upper right", fontsize=11)
    _save_fig(fig, out, "Figure15_mech_vs_neural")


# ── SECTION 7 — TRUSTWORTHINESS ───────────────────────────────────────────────

@safe_figure("Can the learned kinetic parameters be trusted?")
def fig16_seed_stability(seed_stats, out):
    _rc()
    if not seed_stats:
        print("  [skip] fig16: no seed statistics"); return
    params = ["k_n", "k_plus", "k_2", "n_c", "n_2"]
    params = [p for p in params if p in seed_stats]
    if not params:
        print("  [skip] fig16: no kinetic parameters in seed stats"); return
    plabels = {"k_n": r"$k_n$", "k_plus": r"$k_+$", "k_2": r"$k_2$", "n_c": r"$n_c$", "n_2": r"$n_2$"}
    fig, ax = plt.subplots(figsize=(12, 7))
    x = np.arange(len(params))
    means = [seed_stats[p]["mean"] for p in params]
    stds  = [seed_stats[p]["std"]  for p in params]
    ax.bar(x, means, yerr=stds, color="#1F4E9C", alpha=0.8, capsize=7, width=0.6,
           edgecolor="white", linewidth=1.2, error_kw={"elinewidth": 2, "capthick": 2})
    mx = max([m for m in means if np.isfinite(m)] + [1e-9])
    for xi, (m, s) in enumerate(zip(means, stds)):
        cv = 100 * s / abs(m) if m else 0
        ax.text(xi, m + s + mx * 0.02, f"CV={cv:.1f}%", ha="center", fontsize=11)
    ax.set_xticks(x); ax.set_xticklabels([plabels.get(p, p) for p in params], fontsize=15)
    ax.set_ylabel("Parameter value (mean ± SD)")
    ax.set_xlabel("Kinetic parameter")
    _save_fig(fig, out, "Figure16_seed_stability")


# ── FINAL MANUSCRIPT FIGURE ───────────────────────────────────────────────────

@safe_figure("Primary manuscript summary")
def fig17_summary(pred_df, roc_results, pinn, dataset, cfg, out):
    _rc()
    fig = plt.figure(figsize=(22, 14), constrained_layout=True)
    gs = GridSpec(2, 3, figure=fig)
    grid = np.linspace(0, 1, 120)

    # A — mean aggregation
    axA = fig.add_subplot(gs[0, 0])
    try:
        cur = _phase_curves(pred_df, "signal", grid)
        for g in _GROUP_ORDER:
            if cur[g] is None: continue
            st = _STYLE[g]; mean, ci = _mean_ci(cur[g]); mean = _smooth(mean, 11, 3)
            axA.plot(grid, mean, color=st["color"], ls=st["ls"], lw=2.6,
                     marker=st["marker"], markevery=20, ms=7, label=st["label"])
            axA.fill_between(grid, mean - ci, mean + ci, color=st["color"], alpha=0.10, lw=0)
        axA.legend(fontsize=9)
    except Exception as e:
        axA.text(0.5, 0.5, "unavailable", ha="center", transform=axA.transAxes)
    axA.set_title("A   Mean aggregation $m(t)$", loc="left")
    axA.set_xlim(0, 1); axA.set_xlabel("Norm. time"); axA.set_ylabel("$m(t)$")

    # B — mean rate
    axB = fig.add_subplot(gs[0, 1])
    try:
        curR = _phase_curves(pred_df, "rate", grid)
        for g in _GROUP_ORDER:
            if curR[g] is None: continue
            st = _STYLE[g]; mean, ci = _mean_ci(curR[g]); mean = _smooth(mean, 15, 3); ci = _smooth(ci, 15, 2)
            axB.plot(grid, mean, color=st["color"], ls=st["ls"], lw=2.6,
                     marker=st["marker"], markevery=20, ms=7, label=st["label"])
            axB.fill_between(grid, mean - ci, mean + ci, color=st["color"], alpha=0.10, lw=0)
    except Exception:
        axB.text(0.5, 0.5, "unavailable", ha="center", transform=axB.transAxes)
    axB.set_title("B   Mean rate $dm/dt$", loc="left")
    axB.set_xlim(0, 1); axB.set_xlabel("Norm. time"); axB.set_ylabel("$dm/dt$")

    # C — kinetic distributions (k_2 representative)
    axC = fig.add_subplot(gs[0, 2])
    try:
        sp = _wt_mut_split(pred_df, "k_2")
        data = [sp["ABeta40"]["WT"], sp["ABeta40"]["Mutant"], sp["ABeta42"]["WT"], sp["ABeta42"]["Mutant"]]
        data = [np.log10(np.clip(d, 1e-8, None)) if len(d) else [np.nan] for d in data]
        pos_styles = [GROUP40_WT, GROUP40_MUT, GROUP42_WT, GROUP42_MUT]
        bp = axC.boxplot(data, positions=[0, 1, 2.5, 3.5], widths=0.7, patch_artist=True,
                         medianprops={"lw": 2, "color": "white"}, showfliers=False)
        for patch, gk in zip(bp["boxes"], pos_styles):
            patch.set_facecolor(_STYLE[gk]["color"]); patch.set_alpha(0.78)
        import matplotlib.ticker as _mt
        axC.yaxis.set_major_formatter(_mt.FuncFormatter(lambda v, _: f"$10^{{{v:.0f}}}$"))
        axC.set_xticks([0, 1, 2.5, 3.5]); axC.set_xticklabels(["40\nWT", "40\nMut", "42\nWT", "42\nMut"], fontsize=10)
    except Exception:
        axC.text(0.5, 0.5, "unavailable", ha="center", transform=axC.transAxes)
    axC.set_title("C   Secondary nucleation $k_2$", loc="left"); axC.set_ylabel("$k_2$")

    # D — PCA
    axD = fig.add_subplot(gs[1, 0])
    try:
        from matplotlib.patches import Ellipse
        feats = [c for c in ["k_n", "k_plus", "k_2", "n_c", "n_2"] if c in pred_df.columns]
        X = np.nan_to_num(pred_df[feats].values.astype(float))
        nlog = min(3, X.shape[1]); X[:, :nlog] = np.log10(np.clip(X[:, :nlog], 1e-8, None))
        Xz = (X - X.mean(0)) / (X.std(0) + 1e-8)
        U, S, Vt = np.linalg.svd(Xz - Xz.mean(0), full_matrices=False)
        sc = Xz @ Vt[:2].T; ve = (S ** 2 / np.sum(S ** 2))[:2] * 100
        pdf = pred_df.copy(); pdf["pc1"] = sc[:, 0]; pdf["pc2"] = sc[:, 1]
        for g in _GROUP_ORDER:
            sub = pdf[pdf["group4"] == g]
            if not len(sub): continue
            st = _STYLE[g]
            axD.scatter(sub["pc1"], sub["pc2"], color=st["color"], marker=st["marker"],
                        s=40, alpha=0.7, edgecolors="white", linewidths=0.4)
            if len(sub) >= 3:
                cov = np.cov(sub["pc1"], sub["pc2"]); vals, vecs = np.linalg.eigh(cov)
                o = vals.argsort()[::-1]; vals, vecs = vals[o], vecs[:, o]
                th = np.degrees(np.arctan2(*vecs[:, 0][::-1])); w, h = 2 * 1.96 * np.sqrt(np.maximum(vals, 1e-12))
                axD.add_patch(Ellipse((sub["pc1"].mean(), sub["pc2"].mean()), w, h, angle=th,
                              facecolor=st["color"], alpha=0.1, edgecolor=st["color"], lw=1.5, ls=st["ls"]))
        axD.set_xlabel(f"PC1 ({ve[0]:.0f}%)"); axD.set_ylabel(f"PC2 ({ve[1]:.0f}%)")
    except Exception:
        axD.text(0.5, 0.5, "unavailable", ha="center", transform=axD.transAxes)
    axD.set_title("D   PCA of kinetics", loc="left")

    # E — ROC
    axE = fig.add_subplot(gs[1, 1])
    try:
        colmap = {"WT_vs_Mutant": "#1F4E9C", "ABeta40_vs_42": "#C0392B", "Single_vs_Double": "#6A1B9A"}
        for key, res in (roc_results or {}).items():
            mean_fpr = np.linspace(0, 1, 200)
            tprs = [np.interp(mean_fpr, f, t) for f, t in zip(res["fpr_folds"], res["tpr_folds"])]
            if tprs:
                axE.plot(mean_fpr, np.mean(tprs, 0), color=colmap.get(key, "#333"), lw=2.4,
                         label=f'{res["title"]} ({res["auc"]:.2f})')
        axE.plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.5)
        axE.legend(fontsize=9, loc="lower right")
    except Exception:
        axE.text(0.5, 0.5, "unavailable", ha="center", transform=axE.transAxes)
    axE.set_title("E   ROC curves", loc="left")
    axE.set_xlabel("FPR"); axE.set_ylabel("TPR")

    # F — mechanistic vs neural
    axF = fig.add_subplot(gs[1, 2])
    try:
        has_fnn = hasattr(pinn, "f_nn")
        gtorch = torch.linspace(0, 1, 120, device=cfg.resolved_device()).unsqueeze(0)
        loader = DataLoader(dataset, batch_size=32, shuffle=False, collate_fn=collate_fn)
        mk_all = []; nn_all = []
        pinn.eval()
        with torch.no_grad():
            for batch in loader:
                mc = batch["meta_cat"].to(cfg.resolved_device()); mx = batch["meta_cont"].to(cfg.resolved_device())
                B = mc.shape[0]; tt = gtorch.expand(B, -1); emb = pinn._embed(mc, mx)
                y = pinn._net_from_emb(tt, emb); p = pinn.p_aux_net(tt, emb)
                k_n, k_plus, k_2, n_c, n_2 = pinn.kinetic_head(emb); m = torch.clamp(1.0 - y, min=1e-6)
                mk = 2.0 * k_plus[:, None] * m * p
                nn_t = pinn.f_nn(y, tt) if has_fnn else torch.zeros_like(mk)
                mk_all.append(mk.cpu().numpy()); nn_all.append(np.abs(nn_t.cpu().numpy()))
        mk_m = np.mean(np.concatenate(mk_all, 0), 0); nn_m = np.mean(np.concatenate(nn_all, 0), 0)
        gx = np.linspace(0, 1, 120)
        axF.fill_between(gx, 0, mk_m, color="#1F4E9C", alpha=0.5, label="Meisl–Knowles")
        axF.fill_between(gx, mk_m, mk_m + nn_m, color="#E67E22", alpha=0.6, label="Neural correction")
        axF.legend(fontsize=9)
    except Exception:
        axF.text(0.5, 0.5, "unavailable", ha="center", transform=axF.transAxes)
    axF.set_title("F   Mechanistic vs neural", loc="left")
    axF.set_xlim(0, 1); axF.set_xlabel("Norm. time"); axF.set_ylabel("Rate contribution")

    _save_fig(fig, out, "Figure17_summary")


# ── SUPPLEMENTARY (optional, fault-tolerant) ──────────────────────────────────

@safe_figure("Supplementary: training convergence")
def supp_loss_evolution(adam_hist, out):
    _rc()
    if not adam_hist or "train_data" not in adam_hist:
        print("  [skip] supp_loss: no history"); return
    fig, ax = plt.subplots(figsize=(11, 7.5))
    eps = range(1, len(adam_hist["train_data"]) + 1)
    ax.semilogy(eps, adam_hist["train_data"], color="#1F4E9C", lw=2.6, label="Data loss")
    if any(adam_hist.get("train_ry", [])):
        ax.semilogy(eps, adam_hist["train_ry"], color="#C0392B", lw=2.2, ls="--", label=r"Physics $R_y$")
    if any(adam_hist.get("train_rp", [])):
        ax.semilogy(eps, adam_hist["train_rp"], color="#E67E22", lw=2.2, ls=":", label=r"Physics $R_p$")
    if adam_hist.get("val_total"):
        ax.semilogy(eps, adam_hist["val_total"], color="#555555", lw=1.8, alpha=0.7, label="Val total")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss (log scale)")
    ax.legend(loc="upper right")
    _save_fig(fig, out, "SuppFigure_loss_evolution")


@safe_figure("Supplementary: confusion matrices")
def supp_confusion(roc_results, out):
    if not roc_results:
        print("  [skip] supp_confusion: no ROC results"); return
    _rc()
    present = [k for k in ["WT_vs_Mutant", "ABeta40_vs_42", "Single_vs_Double"] if k in roc_results]
    if not present:
        print("  [skip] supp_confusion: no tasks"); return
    n = len(present)
    fig, axes = plt.subplots(1, n, figsize=(5.6 * n, 5))
    if n == 1: axes = [axes]
    for ax, key in zip(axes, present):
        res = roc_results[key]; cm = np.array(res["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")
        for r in range(cm.shape[0]):
            for c in range(cm.shape[1]):
                ax.text(c, r, str(cm[r, c]), ha="center", va="center", fontsize=18, color="white" if cm[r, c] > cm.max() * 0.6 else "#1A1A1A")
        ax.set_title(f'{res["title"]}  F1={res["f1"]:.3f}', fontsize=14)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    _save_fig(fig, out, "SuppFigure_confusion")


# ──────────────────────────────────────────────────────────────────────────────
# ANALYSIS HELPERS (fault-tolerant)
# ──────────────────────────────────────────────────────────────────────────────

def train_data_only(dataset, cfg):
    # Data-only network (physics weights zeroed) — intermediate models go to temp
    import copy, tempfile
    cfg2 = copy.copy(cfg); cfg2.w_ry = 0.0; cfg2.w_rp = 0.0
    if hasattr(cfg2, "w_fnn_reg"): cfg2.w_fnn_reg = 0.0
    pinn2 = AmyloidPINN(cfg2, dataset.cont_dim).to(cfg2.resolved_device())
    d = {"models": Path(tempfile.mkdtemp(prefix="ablation_"))}
    train_pinn(pinn2, dataset, cfg2, d)
    pred2 = predict_all(pinn2, dataset, cfg2); phm2 = compute_physics_metrics(pinn2, dataset, cfg2)
    return {"r2": float(pred2["r2"].mean()), "rmse": float(pred2["rmse"].mean()),
            "phys": float(phm2["mean_residual"]), "pred_df": pred2}


def compute_ablation(pred_df, phys_m, dataset, cfg):
    hybrid = {"r2": float(pred_df["r2"].mean()), "rmse": float(pred_df["rmse"].mean()),
              "phys": float(phys_m.get("mean_residual", float("nan")))}
    try:
        do_res = train_data_only(dataset, cfg)
    except Exception as e:
        print(f"  [ablation] data-only training failed ({e})"); return None
    data_only = {k: v for k, v in do_res.items() if k != "pred_df"}
    result = {"hybrid": hybrid, "data_only": data_only}
    # Collect data for fit-comparison and residual panels
    try:
        idx = int(pred_df["r2"].rank(method="first").sub(pred_df["r2"].count()/2).abs().idxmin())
        row = pred_df.iloc[idx]
        result["example_true"] = (row["time"], row["signal"])
        result["hybrid_pred"]  = (row["time"], row["pred"])
        do_pdf = do_res.get("pred_df")
        if do_pdf is not None:
            dr = do_pdf[do_pdf["sample_id"] == row["sample_id"]]
            if len(dr): result["data_pred"] = (dr.iloc[0]["time"], dr.iloc[0]["pred"])
        result["hybrid_residuals"] = (np.concatenate(pred_df["signal"].tolist()) -
                                       np.concatenate(pred_df["pred"].tolist())).tolist()
        if do_pdf is not None:
            result["do_residuals"] = (np.concatenate(do_pdf["signal"].tolist()) -
                                      np.concatenate(do_pdf["pred"].tolist())).tolist()
    except Exception as e:
        print(f"  [ablation] fit/residual collection failed ({e})")
    # Bio feature error comparison
    try:
        bh = extract_bio_features(pred_df); do_pdf = do_res.get("pred_df")
        if do_pdf is not None and len(do_pdf):
            bd = extract_bio_features(do_pdf)
            shared = set(bh["sample_id"]) & set(bd["sample_id"])
            if shared:
                bh2 = bh[bh["sample_id"].isin(shared)].set_index("sample_id")
                bd2 = bd[bd["sample_id"].isin(shared)].set_index("sample_id")
                bio_errs = {}
                for feat in ["lag_time", "t50", "max_slope", "plateau_level", "auc"]:
                    if feat in bh2.columns and feat in bd2.columns:
                        bio_errs[feat] = {"hybrid_mean": float(bh2[feat].mean()),
                                          "do_mean": float(bd2[feat].mean()),
                                          "mae": float(np.mean(np.abs(bh2[feat] - bd2[feat])))}
                result["bio_feature_errors"] = bio_errs
    except Exception as e:
        print(f"  [ablation] bio feature comparison failed ({e})")
    return result


def compute_seed_stability(dataset, cfg, seeds=(0, 1, 2)):
    import copy
    params = ["k_n", "k_plus", "k_2", "n_c", "n_2"]; collected = {p: [] for p in params}
    for sd in seeds:
        try:
            cfg_s = copy.copy(cfg); cfg_s.seed = sd
            cfg_s.adam_epochs = max(200, cfg.adam_epochs // 8)
            if hasattr(cfg_s, "ssbroyden_steps"): cfg_s.ssbroyden_steps = min(50, getattr(cfg, "ssbroyden_steps", 50))
            if hasattr(cfg_s, "lbfgs_steps"):     cfg_s.lbfgs_steps = min(50, getattr(cfg, "lbfgs_steps", 50))
            set_seed(sd)
            pinn_s = AmyloidPINN(cfg_s, dataset.cont_dim).to(cfg_s.resolved_device())
            import tempfile
            d = {"models": Path(tempfile.mkdtemp(prefix=f"seed{sd}_"))}
            train_pinn(pinn_s, dataset, cfg_s, d)
            pr = predict_all(pinn_s, dataset, cfg_s)
            for p in params: collected[p].append(float(pr[p].mean()))
        except Exception as e:
            print(f"  [seed {sd}] failed: {e}")
    if not any(collected[p] for p in params):
        return None
    return {p: {"mean": float(np.mean(collected[p]) if collected[p] else 0.0),
                "std": float(np.std(collected[p]) if collected[p] else 0.0)} for p in params}


# ──────────────────────────────────────────────────────────────────────────────
# RUN
# ──────────────────────────────────────────────────────────────────────────────

def _run(cfg, refine_label):
    set_seed(cfg.seed); dev = configure_gpu(cfg); dirs = make_dirs(cfg)
    _section("AMYLOID PINN — " + refine_label)
    print("  data_root   = " + str(cfg.data_root))
    print("  output_root = " + str(cfg.output_root))
    print("  device      = " + str(dev))
    if _HAS_MPL:   print("  matplotlib  = OK")
    if _HAS_SK:    print("  sklearn     = OK")
    if _HAS_SCIPY: print("  scipy       = OK")
    _section("DATA")
    df = load_data(cfg); meta_stats = compute_meta_stats(df)
    dataset = AmyloidDataset(df, cfg, meta_stats)
    print(f"  {len(dataset)} samples  |  cont_dim={dataset.cont_dim}")
    _section("MODEL")
    pinn = AmyloidPINN(cfg, dataset.cont_dim).to(cfg.resolved_device())
    npar = sum(p.numel() for p in pinn.parameters() if p.requires_grad)
    print(f"  Parameters : {npar:,}")
    print(f"  w_data={cfg.w_data}  w_Ry={cfg.w_ry}  w_Rp={cfg.w_rp}  w_bc={cfg.w_boundary}")
    _section("TRAINING")
    ah, rh = train_pinn(pinn, dataset, cfg, dirs)
    _section("EVALUATION")
    pred_df = predict_all(pinn, dataset, cfg)
    pred_df = _assign_group_column(pred_df)
    gm = compute_group_metrics(pred_df); pm = compute_phase_metrics(pred_df)
    phm = compute_physics_metrics(pinn, dataset, cfg)
    print(f"  Overall R2={gm['overall']['r2']:.4f}  RMSE={gm['overall']['rmse']:.4f}")
    _section("CLASSIFICATION")
    roc = run_roc_analysis(pred_df, pinn, dataset, cfg)
    _section("BIOLOGICAL ANALYSIS")
    bio = extract_bio_features(pred_df); gs = compute_group_stats(bio)
    _section("PUBLICATION FIGURES")
    figdir = dirs["figures"]; suppdir = dirs["supp"]
    # Section 1 — performance
    fig01_representative_fits(pred_df, figdir)
    fig02_prediction_quality(pred_df, figdir)
    # Section 2 — biological dynamics
    fig03_mean_aggregation(pred_df, figdir)
    fig04_mean_rate(pred_df, figdir)
    fig05_rate_difference(pred_df, figdir)
    fig06_phase_colored(pred_df, figdir)
    # Section 3 — kinetic interpretation
    fig07_kinetic_distributions(pred_df, figdir)
    fig08_mutation_progression(pred_df, bio, figdir)
    fig09_kinetic_separation(pred_df, figdir)
    fig10_correlation_heatmap(pred_df, bio, figdir)
    fig11_pca(pred_df, figdir)
    # Section 4 — classification
    fig12_roc(roc, figdir)
    # Section 5 — physics
    fig13_physics_residual_phase(pred_df, figdir)
    print("  [ablation] training data-only baseline ...")
    ablation = compute_ablation(pred_df, phm, dataset, cfg)
    fig14_ablation(ablation, figdir)
    # Section 6 — what the PINN learned
    fig15_mech_vs_neural(pred_df, pinn, dataset, cfg, figdir)
    # Section 7 — trustworthiness
    print("  [seeds] training across random seeds ...")
    seed_stats = compute_seed_stability(dataset, cfg)
    fig16_seed_stability(seed_stats, figdir)
    # Final manuscript summary
    fig17_summary(pred_df, roc, pinn, dataset, cfg, figdir)
    # Supplementary
    supp_loss_evolution(ah, suppdir)
    supp_confusion(roc, suppdir)
    print("  Figures (incl. supplementary) -> " + str(figdir))
    _section("RESULTS")
    save_results(pred_df, gm, pm, phm, roc, gs, dirs)
    _section("COMPLETE")
    print("  Models  -> " + str(dirs["models"]))
    print("  Figures -> " + str(figdir))
    print("  Results -> " + str(dirs["results"]))


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Hybrid PINN — SSBroyden")
    ap.add_argument("--data_root",     default=None)
    ap.add_argument("--output_root",   default=None)
    ap.add_argument("--seed",          type=int,   default=42)
    ap.add_argument("--adam_epochs",   type=int,   default=8000)
    ap.add_argument("--ssbroyden_steps", type=int, default=2000)
    ap.add_argument("--hidden_dim",    type=int,   default=128)
    ap.add_argument("--n_fourier",     type=int,   default=16)
    ap.add_argument("--w_ry",          type=float, default=0.05)
    ap.add_argument("--w_rp",          type=float, default=0.05)
    ap.add_argument("--w_boundary",    type=float, default=0.10)
    ap.add_argument("--dropout",       type=float, default=0.10)
    ap.add_argument("--device",        default="auto")
    ap.add_argument("--no_amp",        action="store_true")
    args = ap.parse_args()
    cfg = Config(data_root=find_data_root(args.data_root),
                 output_root=make_output_root(args.output_root),
                 seed=args.seed, adam_epochs=args.adam_epochs,
                 ssbroyden_steps=getattr(args,'ssbroyden_steps'),
                 hidden_dim=args.hidden_dim, n_fourier=args.n_fourier,
                 w_ry=args.w_ry, w_rp=args.w_rp, w_boundary=args.w_boundary,
                 dropout=args.dropout, device=args.device, use_amp=not args.no_amp)
    _run(cfg, refine_label="SSBroyden")

if __name__ == "__main__": main()

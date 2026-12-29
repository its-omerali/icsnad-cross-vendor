"""Feature-Tokenizer Transformer (FT-Transformer) for ICS-NAD.

Design choices
--------------
This module implements a lightweight FT-Transformer in the spirit of
Gorishniy et al. (NeurIPS 2021), adapted for the 46 numeric flow
features of ICS-NAD. We additionally infuse semantic group embeddings
so the attention mechanism receives a prior about which features
belong together (packet counts, byte statistics, TCP-flag rates,
timing, payload). This is the "feature infusion" step.

Pipeline per sample:
    x (46,) -> feature tokenizer -> (46, d_model)  [+group embedding]
    prepend learned [CLS] token               -> (47, d_model)
    N transformer encoder blocks (self-attention + FFN + residual)
    pool [CLS] -> linear(d_model, 2) -> logits

The attention weights of the [CLS] token in the final block give
an interpretable per-feature importance that complements SHAP and
LIME.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


# Feature list copied from src/icsnad/data.py so this module is
# self-contained. The order matters: it is the column order of X.
NUMERIC_FEATURES: Sequence[str] = (
    "sPackets", "rPackets", "sBytesSum", "rBytesSum", "sBytesMax",
    "rBytesMax", "sBytesMin", "rBytesMin", "sBytesAvg", "rBytesAvg",
    "sLoad", "rLoad", "sPayloadSum", "rPayloadSum", "sPayloadMax",
    "rPayloadMax", "sPayloadMin", "rPayloadMin", "sPayloadAvg",
    "rPayloadAvg", "sInterPacketAvg", "rInterPacketAvg", "sttl",
    "rttl", "sAckRate", "rAckRate", "sUrgRate", "rUrgRate", "sPushRate",
    "rPushRate", "sResetRate", "rResetRate", "sSynRate", "rSynRate",
    "sFinRate", "rFinRate", "sWinTCP", "rWinTCP", "sFragmentRate",
    "rFragmentRate", "sAckDelayMax", "rAckDelayMax", "sAckDelayMin",
    "rAckDelayMin", "sAckDelayAvg", "rAckDelayAvg",
)


# Each feature belongs to exactly one semantic group. Group ids are the
# "feature infusion" prior fed to the transformer.
_GROUP_MAP = {
    "packet": {"sPackets", "rPackets"},
    "byte":   {"sBytesSum", "rBytesSum", "sBytesMax", "rBytesMax",
               "sBytesMin", "rBytesMin", "sBytesAvg", "rBytesAvg",
               "sLoad", "rLoad"},
    "payload": {"sPayloadSum", "rPayloadSum", "sPayloadMax",
                "rPayloadMax", "sPayloadMin", "rPayloadMin",
                "sPayloadAvg", "rPayloadAvg"},
    "timing": {"sInterPacketAvg", "rInterPacketAvg", "sttl", "rttl",
               "sAckDelayMax", "rAckDelayMax", "sAckDelayMin",
               "rAckDelayMin", "sAckDelayAvg", "rAckDelayAvg"},
    "tcp_flag": {"sAckRate", "rAckRate", "sUrgRate", "rUrgRate",
                 "sPushRate", "rPushRate", "sResetRate", "rResetRate",
                 "sSynRate", "rSynRate", "sFinRate", "rFinRate"},
    "window":  {"sWinTCP", "rWinTCP"},
    "frag":    {"sFragmentRate", "rFragmentRate"},
}
GROUP_ORDER = ("packet", "byte", "payload", "timing", "tcp_flag",
               "window", "frag")
GROUP_IDS = np.zeros(len(NUMERIC_FEATURES), dtype=np.int64)
for gi, g in enumerate(GROUP_ORDER):
    for fname in _GROUP_MAP[g]:
        if fname in NUMERIC_FEATURES:
            GROUP_IDS[NUMERIC_FEATURES.index(fname)] = gi


@dataclass
class FTConfig:
    d_model: int = 24
    n_layers: int = 2
    n_heads: int = 4
    ff_dim: int = 48
    dropout: float = 0.1
    n_classes: int = 2
    n_features: int = len(NUMERIC_FEATURES)
    n_groups: int = len(GROUP_ORDER)
    use_group_embedding: bool = True
    group_ids: tuple = field(default_factory=lambda: tuple(GROUP_IDS.tolist()))


class FeatureTokenizer(nn.Module):
    """Turn a numeric feature vector into a sequence of embeddings.

    Each feature i gets its own weight vector W_i (d_model,) and bias
    b_i (d_model,), so the embedding of feature i is W_i * x_i + b_i.
    This is the "tokenizer" of FT-Transformer.
    """

    def __init__(self, cfg: FTConfig):
        super().__init__()
        self.W = nn.Parameter(torch.randn(cfg.n_features, cfg.d_model) * 0.02)
        self.b = nn.Parameter(torch.zeros(cfg.n_features, cfg.d_model))
        if cfg.use_group_embedding:
            self.group_emb = nn.Embedding(cfg.n_groups, cfg.d_model)
            self.register_buffer("group_ids",
                                 torch.tensor(cfg.group_ids, dtype=torch.long))
        else:
            self.group_emb = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, n_features)
        # Each feature becomes a token of width d_model.
        tokens = x.unsqueeze(-1) * self.W + self.b
        if self.group_emb is not None:
            tokens = tokens + self.group_emb(self.group_ids)
        return tokens  # (B, n_features, d_model)


class TransformerBlock(nn.Module):
    def __init__(self, cfg: FTConfig):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            cfg.d_model, cfg.n_heads,
            dropout=cfg.dropout, batch_first=True,
        )
        self.ff = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.ff_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.ff_dim, cfg.d_model),
        )
        self.n1 = nn.LayerNorm(cfg.d_model)
        self.n2 = nn.LayerNorm(cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        h = self.n1(x)
        attn_out, attn_w = self.attn(h, h, h, need_weights=return_attn,
                                     average_attn_weights=True)
        x = x + self.drop(attn_out)
        x = x + self.drop(self.ff(self.n2(x)))
        return (x, attn_w) if return_attn else x


class FTTransformer(nn.Module):
    def __init__(self, cfg: FTConfig | None = None):
        super().__init__()
        self.cfg = cfg or FTConfig()
        self.tokenizer = FeatureTokenizer(self.cfg)
        self.cls = nn.Parameter(torch.randn(1, 1, self.cfg.d_model) * 0.02)
        self.blocks = nn.ModuleList(
            [TransformerBlock(self.cfg) for _ in range(self.cfg.n_layers)]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(self.cfg.d_model),
            nn.Linear(self.cfg.d_model, self.cfg.n_classes),
        )

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        tokens = self.tokenizer(x)  # (B, F, d)
        cls = self.cls.expand(tokens.size(0), -1, -1)  # (B, 1, d)
        seq = torch.cat([cls, tokens], dim=1)          # (B, 1+F, d)
        attn_all = []
        for i, blk in enumerate(self.blocks):
            if return_attn and i == self.cfg.n_layers - 1:
                seq, aw = blk(seq, return_attn=True)
                attn_all.append(aw)
            else:
                seq = blk(seq)
        logits = self.head(seq[:, 0])  # pool [CLS]
        if return_attn:
            return logits, attn_all[-1]  # (B, 1+F, 1+F)
        return logits


def train_ft_transformer(
    X_tr: np.ndarray, y_tr: np.ndarray,
    X_va: np.ndarray, y_va: np.ndarray,
    *,
    cfg: FTConfig | None = None,
    epochs: int = 25,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    device: str | torch.device = "cpu",
    seed: int = 0,
    verbose: bool = False,
) -> tuple[FTTransformer, dict]:
    """Train FT-Transformer and return (model, history)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = cfg or FTConfig()
    model = FTTransformer(cfg).to(device)
    class_counts = np.bincount(y_tr, minlength=2).astype(np.float32)
    class_weight = torch.tensor(class_counts.sum() / (2 * class_counts + 1e-6),
                                 dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weight)
    opt = torch.optim.Adam(model.parameters(), lr=lr,
                           weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    tr_ds = TensorDataset(torch.tensor(X_tr, dtype=torch.float32),
                          torch.tensor(y_tr, dtype=torch.long))
    tr_dl = DataLoader(tr_ds, batch_size=batch_size, shuffle=True,
                       drop_last=False)
    va_X = torch.tensor(X_va, dtype=torch.float32, device=device)
    va_y_np = y_va.astype(np.int64)

    hist = {"val_AP": [], "val_loss": [], "train_loss": []}
    best_ap = -1.0
    best_state = None
    from sklearn.metrics import average_precision_score

    for ep in range(epochs):
        model.train()
        tot = 0.0
        n = 0
        for xb, yb in tr_dl:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            tot += loss.item() * xb.size(0)
            n += xb.size(0)
        sched.step()
        model.eval()
        with torch.no_grad():
            probs = torch.softmax(model(va_X), dim=1)[:, 1].cpu().numpy()
        ap = (float(average_precision_score(va_y_np, probs))
              if va_y_np.sum() > 0 else float("nan"))
        hist["train_loss"].append(tot / max(n, 1))
        hist["val_AP"].append(ap)
        if ap > best_ap:
            best_ap = ap
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        if verbose:
            print(f"    ep {ep+1:02d}  train_loss {tot/max(n,1):.4f}  "
                  f"val_AP {ap:.4f}")
    if best_state is not None:
        model.load_state_dict(best_state)
    hist["best_val_AP"] = best_ap
    return model, hist


@torch.no_grad()
def predict_proba(model: FTTransformer, X: np.ndarray,
                  batch_size: int = 2048,
                  device: str | torch.device = "cpu") -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.tensor(X[i:i+batch_size], dtype=torch.float32,
                          device=device)
        probs = torch.softmax(model(xb), dim=1)[:, 1].cpu().numpy()
        out.append(probs)
    return np.concatenate(out) if out else np.array([])


@torch.no_grad()
def mean_cls_attention(model: FTTransformer, X: np.ndarray,
                       batch_size: int = 1024,
                       device: str | torch.device = "cpu") -> np.ndarray:
    """Return the mean attention weight from [CLS] to each feature,
    averaged over the samples in X. Shape: (n_features,)."""
    model.eval()
    acc = np.zeros(len(NUMERIC_FEATURES), dtype=np.float64)
    nseen = 0
    for i in range(0, len(X), batch_size):
        xb = torch.tensor(X[i:i+batch_size], dtype=torch.float32,
                          device=device)
        _, aw = model(xb, return_attn=True)
        # aw: (B, 1+F, 1+F). CLS attends via row 0; feature tokens at cols 1:
        a_cls = aw[:, 0, 1:].cpu().numpy()  # (B, F)
        acc += a_cls.sum(axis=0)
        nseen += xb.size(0)
    return acc / max(nseen, 1)

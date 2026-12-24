"""
Jed vs. The Market — PyTorch Cross-Sectional Alpha Model & Time-Budgeted Training Loop.
Single mutable file for the Karpathy autoresearch loop (aligned with karpathy/autoresearch/train.py).
Usage: uv run train.py
"""

from __future__ import annotations

import gc
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from prepare import (
    DATASET_PATH,
    NUM_FEATURES,
    TIME_BUDGET,
    evaluate_score,
    get_best_device,
    make_dataloader,
)

MODEL_PATH = Path(__file__).resolve().parent / "data" / "model.pt"

STRATEGY_NAME = "StockAlphaNet (~114k PyTorch ResNet)"
STRATEGY_HYPOTHESIS = (
    "Shared cross-sectional PyTorch residual network (~114k params) with RMSNorm, ReLU^2, "
    "x0 skip connections, and Huber + rank-correlation loss trained across Russell 1000 features."
)

# ---------------------------------------------------------------------------
# Model & Training Configuration (Hyperparameters)
# ---------------------------------------------------------------------------

@dataclass
class ModelConfig:
    n_features: int = NUM_FEATURES
    d_model: int = 96
    n_layers: int = 3
    mlp_mult: int = 2
    dropout: float = 0.15
    softcap: float = 0.50

    # Optimizer & schedule
    lr: float = 1.5e-3
    scalar_lr: float = 5e-3
    weight_decay: float = 1e-2
    beta1: float = 0.90
    beta2: float = 0.95
    grad_clip: float = 1.0
    batch_size: int = 512
    warmup_ratio: float = 0.08
    warmdown_ratio: float = 0.40
    final_lr_frac: float = 0.05

    # Loss & portfolio mapping
    rank_loss_weight: float = 0.25
    top_k: int = 8
    max_single_weight: float = 0.22
    spy_core_floor: float = 0.15


# ---------------------------------------------------------------------------
# PyTorch Model (Karpathy-style RMSNorm, ReLU^2 MLP, x0 & resid lambdas)
# ---------------------------------------------------------------------------

def norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),))


class AlphaResBlock(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        hidden = cfg.d_model * cfg.mlp_mult
        self.c_fc = nn.Linear(cfg.d_model, hidden, bias=False)
        self.c_proj = nn.Linear(hidden, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.c_fc(norm(x))
        h = F.relu(h).square()
        h = self.drop(h)
        h = self.c_proj(h)
        return x + h


class StockAlphaNet(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.in_proj = nn.Linear(cfg.n_features, cfg.d_model, bias=False)
        self.blocks = nn.ModuleList([AlphaResBlock(cfg) for _ in range(cfg.n_layers)])
        self.resid_lambdas = nn.Parameter(torch.ones(cfg.n_layers))
        self.x0_lambdas = nn.Parameter(torch.full((cfg.n_layers,), 0.1))
        self.head = nn.Linear(cfg.d_model, 1, bias=False)
        self.init_weights()

    @torch.no_grad()
    def init_weights(self) -> None:
        nn.init.normal_(self.in_proj.weight, mean=0.0, std=0.05)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
        for block in self.blocks:
            nn.init.normal_(block.c_fc.weight, mean=0.0, std=0.05)
            nn.init.zeros_(block.c_proj.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = norm(self.in_proj(x))
        x0 = x
        for i, block in enumerate(self.blocks):
            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            x = block(x)
        x = norm(x)
        out = self.head(x)
        cap = self.cfg.softcap
        return cap * torch.tanh(out / cap)


# ---------------------------------------------------------------------------
# Loss, Optimizer & LR Schedule
# ---------------------------------------------------------------------------

def compute_loss(preds: torch.Tensor, targets: torch.Tensor, rank_weight: float = 0.25) -> torch.Tensor:
    huber = F.smooth_l1_loss(preds, targets, beta=0.05)
    if preds.numel() < 4 or rank_weight <= 0.0:
        return huber
    # Cross-sectional cosine correlation loss (rewards ranking winners above losers)
    p_c = preds - preds.mean()
    t_c = targets - targets.mean()
    denom = (p_c.norm() * t_c.norm()).clamp_min(1e-8)
    corr_loss = 1.0 - (p_c * t_c).sum() / denom
    return huber + rank_weight * corr_loss


def setup_optimizer(model: StockAlphaNet, cfg: ModelConfig) -> torch.optim.Optimizer:
    matrix_params = []
    scalar_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2:
            matrix_params.append(p)
        else:
            scalar_params.append(p)
    param_groups = [
        {"params": matrix_params, "lr": cfg.lr, "weight_decay": cfg.weight_decay},
        {"params": scalar_params, "lr": cfg.scalar_lr, "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(param_groups, betas=(cfg.beta1, cfg.beta2), eps=1e-8)
    for g in opt.param_groups:
        g["initial_lr"] = g["lr"]
    return opt


def get_lr_multiplier(progress: float, cfg: ModelConfig) -> float:
    if progress < cfg.warmup_ratio and cfg.warmup_ratio > 0:
        return (progress + 1e-6) / cfg.warmup_ratio
    if progress < 1.0 - cfg.warmdown_ratio:
        return 1.0
    cooldown = max(0.0, (1.0 - progress) / max(1e-6, cfg.warmdown_ratio))
    return cooldown * 1.0 + (1.0 - cooldown) * cfg.final_lr_frac


# ---------------------------------------------------------------------------
# Portfolio Weight Mapping (Inference)
# ---------------------------------------------------------------------------

@torch.no_grad()
def predict_weights(
    model: nn.Module,
    latest_x: torch.Tensor,
    latest_tickers: list[str],
    cfg: ModelConfig | None = None,
    device: str = "cpu",
) -> dict[str, float]:
    """Convert trained model predictions on today's universe into target portfolio weights."""
    c = cfg or getattr(model, "cfg", ModelConfig())
    if latest_x is None or latest_x.numel() == 0 or not latest_tickers:
        return {}
    model.eval()
    preds = model(latest_x.to(device)).squeeze(-1).detach().cpu().tolist()
    if isinstance(preds, float):
        preds = [preds]

    scored = sorted(
        [(float(p), t) for p, t in zip(preds, latest_tickers) if t != "SPY" and float(p) > 0.0],
        reverse=True,
    )[: c.top_k]

    if not scored:
        return {"SPY": c.spy_core_floor} if "SPY" in latest_tickers else {}

    total_score = sum(p for p, _ in scored)
    spy_alloc = c.spy_core_floor if "SPY" in latest_tickers else 0.0
    stock_budget = max(0.0, 1.0 - spy_alloc)

    weights: dict[str, float] = {}
    for p, t in scored:
        w = min(c.max_single_weight, stock_budget * (p / total_score))
        if w >= 0.02:
            weights[t] = round(w, 4)

    slack = max(0.0, 1.0 - sum(weights.values()))
    if "SPY" in latest_tickers and slack > 0.01:
        weights["SPY"] = round(min(c.max_single_weight, max(spy_alloc, slack * 0.5)), 4)

    total_w = sum(weights.values())
    if total_w > 1.0 and total_w > 0:
        scale = 1.0 / total_w
        weights = {k: round(v * scale, 4) for k, v in weights.items() if v * scale >= 0.01}
    return weights


def predict_weights_from_checkpoint(
    ckpt_path: Path,
    latest_x: torch.Tensor,
    latest_tickers: list[str],
    device: str | None = None,
) -> dict[str, float]:
    """Load saved data/model.pt checkpoint and compute target portfolio weights."""
    dev = device or get_best_device()
    payload = torch.load(ckpt_path, map_location=dev, weights_only=False)
    cfg_dict = payload.get("config", {})
    cfg = ModelConfig(**{k: v for k, v in cfg_dict.items() if k in ModelConfig.__dataclass_fields__})
    model = StockAlphaNet(cfg).to(dev)
    model.load_state_dict(payload["state_dict"])
    return predict_weights(model, latest_x, latest_tickers, cfg=cfg, device=dev)


# ---------------------------------------------------------------------------
# Time-Budgeted Training Loop (Karpathy train.py pattern)
# ---------------------------------------------------------------------------

def train_and_eval(
    dataset: dict[str, Any] | None = None,
    time_budget: float = TIME_BUDGET,
    save_path: Path | None = MODEL_PATH,
    device: str | None = None,
    cfg: ModelConfig | None = None,
) -> dict[str, Any]:
    t_start = time.time()
    dev = device or get_best_device()
    c = cfg or ModelConfig()
    ds = dataset if dataset is not None else torch.load(DATASET_PATH, map_location="cpu", weights_only=False)

    torch.manual_seed(42)
    model = StockAlphaNet(c).to(dev)
    optimizer = setup_optimizer(model, c)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    train_loader = make_dataloader(ds, split="train", batch_size=min(c.batch_size, max(16, ds["train_x"].shape[0])), device=dev)

    smooth_loss = 0.0
    total_training_time = 0.0
    step = 0

    model.train()
    while True:
        t0 = time.time()
        bx, by, _ = next(train_loader)
        preds = model(bx).squeeze(-1)
        loss = compute_loss(preds, by, rank_weight=c.rank_loss_weight)
        loss.backward()
        if c.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), c.grad_clip)

        progress = min(total_training_time / max(0.1, time_budget), 1.0)
        lrm = get_lr_multiplier(progress, c)
        for g in optimizer.param_groups:
            g["lr"] = g["initial_lr"] * lrm
        optimizer.step()
        model.zero_grad(set_to_none=True)

        loss_f = float(loss.detach().item())
        if math.isnan(loss_f) or loss_f > 100.0:
            raise RuntimeError(f"Training diverged (loss={loss_f})")

        dt_sec = time.time() - t0
        if step > 2:
            total_training_time += dt_sec
        smooth_loss = 0.9 * smooth_loss + 0.1 * loss_f

        if step == 0:
            gc.collect()

        step += 1
        if step >= 5 and total_training_time >= time_budget:
            break

    metrics = evaluate_score(model, ds, device=dev, top_k=c.top_k)
    t_end = time.time()

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "config": asdict(c),
                "metrics": metrics,
                "num_params": num_params,
                "strategy_name": STRATEGY_NAME,
            },
            save_path,
        )

    return {
        **metrics,
        "training_seconds": round(total_training_time, 1),
        "total_seconds": round(t_end - t_start, 1),
        "num_steps": step,
        "num_params": num_params,
        "num_params_K": round(num_params / 1000.0, 1),
        "strategy_name": STRATEGY_NAME,
    }


if __name__ == "__main__":
    res = train_and_eval()
    print("---")
    for k in (
        "val_score",
        "val_excess_pct",
        "beat_spy_rate",
        "max_drawdown_pct",
        "training_seconds",
        "total_seconds",
        "num_steps",
        "num_params_K",
        "samples",
    ):
        print(f"{k}: {res.get(k)}")

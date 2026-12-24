"""
Fixed data preparation, Russell 1000 cache, causal dataloaders, and evaluation harness.
Read-only to the autoresearch agent (Karpathy prepare.py equivalent).
Usage: uv run prepare.py
"""

from __future__ import annotations

import io
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import torch
import yfinance as yf

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
DATASET_PATH = CACHE_DIR / "dataset.pt"
RUSSELL_CACHE_PATH = DATA_DIR / "russell1000.json"

TIME_BUDGET = int(os.environ.get("JED_TIME_BUDGET", "120"))
HORIZON_DAYS = 20
NUM_FEATURES = 16

CORE_ETFS = ["SPY", "QQQ", "TLT", "GLD", "XLV", "XLE", "XLF", "XLP", "XLK", "XLI", "IWM"]
FALLBACK_SEED = [
    "NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "META", "AVGO", "TSLA", "BRK-B", "LLY",
    "JPM", "V", "UNH", "XOM", "COST", "MA", "HD", "PG", "JNJ", "ABBV",
    "WMT", "NFLX", "ORCL", "CRM", "AMD", "PEP", "KO", "MRK", "BAC", "CVX",
    "TMO", "ACN", "MCD", "CSCO", "ADBE", "ABT", "LIN", "WFC", "DHR", "TXN",
    "PM", "DIS", "NEE", "VZ", "INTU", "QCOM", "AMGN", "CAT", "GE", "VST",
    *CORE_ETFS,
]


def get_best_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _clean_ticker(sym: str) -> str:
    return sym.strip().upper().replace(".", "-")


def load_russell1000_tickers(cache_path: Path = RUSSELL_CACHE_PATH, max_age_days: int = 30) -> list[str]:
    """Load Russell 1000 constituents + core ETFs from cache, IWB CSV, or Wikipedia S&P 500+400."""
    if cache_path.exists():
        age_sec = time.time() - cache_path.stat().st_mtime
        if age_sec < max_age_days * 86400:
            try:
                data = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(data, list) and len(data) >= 20:
                    return data
            except Exception:
                pass

    tickers: list[str] = []
    # 1. Try iShares Russell 1000 ETF (IWB) public holdings CSV
    try:
        url = (
            "https://www.ishares.com/us/products/239707/ishares-russell-1000-etf/"
            "1467271812596.ajax?fileType=csv&fileName=IWB_holdings&dataType=fund"
        )
        resp = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
        if resp.status_code == 200 and "Ticker" in resp.text:
            lines = resp.text.splitlines()
            hdr_idx = next((i for i, l in enumerate(lines[:20]) if l.startswith("Ticker,")), None)
            if hdr_idx is not None:
                df = pd.read_csv(io.StringIO("\n".join(lines[hdr_idx:])))
                for raw in df.get("Ticker", []):
                    s = _clean_ticker(str(raw))
                    if s and s.replace("-", "").isalnum() and len(s) <= 6 and s not in {"USD", "CASH"}:
                        tickers.append(s)
    except Exception:
        pass

    # 2. Fallback: Wikipedia S&P 500 + S&P 400 MidCap (~900 liquid US equities)
    if len(tickers) < 200:
        for wiki_url in (
            "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
            "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies",
        ):
            try:
                resp = requests.get(wiki_url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
                if resp.status_code == 200:
                    tables = pd.read_html(io.StringIO(resp.text))
                    for tbl in tables:
                        col = "Symbol" if "Symbol" in tbl.columns else ("Ticker symbol" if "Ticker symbol" in tbl.columns else None)
                        if col:
                            for raw in tbl[col]:
                                s = _clean_ticker(str(raw))
                                if s and len(s) <= 6:
                                    tickers.append(s)
                            break
            except Exception:
                pass

    if len(tickers) < 50:
        tickers = list(FALLBACK_SEED)

    deduped = list(dict.fromkeys([*tickers, *CORE_ETFS]))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(deduped, indent=2), encoding="utf-8")
    return deduped


def download_market_frames(tickers: list[str], period: str = "5y", chunk_size: int = 100) -> dict[str, pd.DataFrame]:
    """Batch-download OHLCV Close prices via yf.download for fast Russell 1000 syncing."""
    frames: dict[str, pd.DataFrame] = {}
    unique = list(dict.fromkeys([_clean_ticker(t) for t in tickers if t]))
    for i in range(0, len(unique), chunk_size):
        chunk = unique[i : i + chunk_size]
        try:
            raw = yf.download(
                chunk,
                period=period,
                group_by="ticker",
                threads=True,
                progress=False,
                auto_adjust=True,
            )
            if raw is None or raw.empty:
                continue
            if len(chunk) == 1:
                t = chunk[0]
                if "Close" in raw.columns:
                    sub = raw[["Close"]].dropna().reset_index()
                    sub.columns = ["Date", "Close"]
                    if len(sub) >= 150:
                        frames[t] = sub
            else:
                for t in chunk:
                    if t in raw.columns.get_level_values(0):
                        sub = raw[t][["Close"]].dropna().reset_index()
                        sub.columns = ["Date", "Close"]
                        if len(sub) >= 150:
                            frames[t] = sub
        except Exception:
            continue
    return frames


def _compute_rsi_series(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / period, adjust=False).mean().replace(0.0, np.nan)
    rs = gain / loss
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def compute_causal_features(df: pd.DataFrame, spy_df: pd.DataFrame) -> pd.DataFrame:
    """Compute 16 strictly causal features per trading day (zero lookahead)."""
    s = df.copy()
    s["Date"] = pd.to_datetime(s["Date"]).dt.normalize()
    s = s.sort_values("Date").drop_duplicates("Date").reset_index(drop=True)

    spy = spy_df.copy()
    spy["Date"] = pd.to_datetime(spy["Date"]).dt.normalize()
    spy = spy.sort_values("Date").drop_duplicates("Date").set_index("Date")["Close"].astype(float)

    c = s["Close"].astype(float)
    spy_aligned = s["Date"].map(spy).ffill().astype(float)

    ret_1 = c.pct_change(1).fillna(0.0)
    ret_5 = c.pct_change(5).fillna(0.0)
    ret_10 = c.pct_change(10).fillna(0.0)
    ret_20 = c.pct_change(20).fillna(0.0)
    ret_60 = c.pct_change(60).fillna(0.0)
    ret_120 = c.pct_change(120).fillna(0.0)

    vol_20 = (ret_1.rolling(20, min_periods=5).std().fillna(0.015) * math.sqrt(252.0)).clip(0.03, 2.0)
    vol_60 = (ret_1.rolling(60, min_periods=10).std().fillna(0.015) * math.sqrt(252.0)).clip(0.03, 2.0)
    rsi_14 = (_compute_rsi_series(c, 14) - 50.0) / 50.0

    ema_20 = c.ewm(span=20, adjust=False).mean()
    ema_50 = c.ewm(span=50, adjust=False).mean()
    ema_spread = ((ema_20 - ema_50) / ema_50.replace(0.0, np.nan)).fillna(0.0)

    sma_200 = c.rolling(200, min_periods=30).mean()
    dist_200 = ((c - sma_200) / sma_200.replace(0.0, np.nan)).fillna(0.0)

    peak_60 = c.rolling(60, min_periods=5).max()
    dd_60 = ((peak_60 - c) / peak_60.replace(0.0, np.nan)).fillna(0.0)

    spy_ret_20 = spy_aligned.pct_change(20).fillna(0.0)
    spy_ret_60 = spy_aligned.pct_change(60).fillna(0.0)
    rel_20 = ret_20 - spy_ret_20
    rel_60 = ret_60 - spy_ret_60

    spy_r1 = spy_aligned.pct_change(1).fillna(0.0)
    spy_vol_20 = (spy_r1.rolling(20, min_periods=5).std().fillna(0.01) * math.sqrt(252.0)).clip(0.03, 1.5)
    spy_sma_200 = spy_aligned.rolling(200, min_periods=30).mean()
    spy_trend_200 = ((spy_aligned - spy_sma_200) / spy_sma_200.replace(0.0, np.nan)).fillna(0.0)

    feat_df = pd.DataFrame({
        "Date": s["Date"],
        "Close": c,
        "f0": ret_1.clip(-0.3, 0.3),
        "f1": ret_5.clip(-0.5, 0.5),
        "f2": ret_10.clip(-0.6, 0.6),
        "f3": ret_20.clip(-0.8, 0.8),
        "f4": ret_60.clip(-1.0, 1.5),
        "f5": ret_120.clip(-1.0, 2.5),
        "f6": vol_20,
        "f7": vol_60,
        "f8": rsi_14,
        "f9": ema_spread.clip(-0.4, 0.4),
        "f10": dist_200.clip(-0.6, 1.0),
        "f11": dd_60.clip(0.0, 0.8),
        "f12": rel_20.clip(-0.8, 0.8),
        "f13": rel_60.clip(-1.0, 1.5),
        "f14": spy_vol_20,
        "f15": spy_trend_200.clip(-0.4, 0.6),
    })
    return feat_df


def build_dataset_from_frames(
    frames_by_ticker: dict[str, pd.DataFrame],
    val_fraction: float = 0.20,
    horizon_days: int = HORIZON_DAYS,
    min_history: int = 160,
) -> dict[str, Any]:
    """Build embargoed causal train/val tensors and latest inference features."""
    spy_df = frames_by_ticker.get("SPY")
    if spy_df is None or spy_df.empty:
        raise ValueError("SPY frame is required to build dataset")

    spy_sorted = spy_df.copy()
    spy_sorted["Date"] = pd.to_datetime(spy_sorted["Date"]).dt.normalize()
    spy_sorted = spy_sorted.sort_values("Date").drop_duplicates("Date").reset_index(drop=True)
    spy_sorted["spy_fwd"] = spy_sorted["Close"].astype(float).shift(-horizon_days) / spy_sorted["Close"].astype(float) - 1.0
    spy_fwd_map = dict(zip(spy_sorted["Date"], spy_sorted["spy_fwd"]))

    all_dates = sorted(spy_sorted["Date"].unique())
    valid_target_dates = [d for d in all_dates[:-horizon_days] if d >= all_dates[min(120, len(all_dates) - 1)]]
    if len(valid_target_dates) < 10:
        raise ValueError("Insufficient date history to split train/val")

    split_idx = max(1, int(len(valid_target_dates) * (1.0 - val_fraction)))
    max_train_date = valid_target_dates[max(0, split_idx - horizon_days - 1)]
    min_val_date = valid_target_dates[split_idx]

    train_x_list, train_y_list = [], []
    val_x_list, val_y_list, val_dates, val_tickers = [], [], [], []
    latest_x_list, latest_tickers = [], []

    feat_cols = [f"f{i}" for i in range(NUM_FEATURES)]
    warmup = 120

    for ticker, df in frames_by_ticker.items():
        if df is None or df.empty or len(df) < min_history:
            continue
        fdf = compute_causal_features(df, spy_sorted)
        if len(fdf) <= warmup:
            continue

        # Latest row for live Day-N inference
        last_row = fdf[feat_cols].iloc[-1].to_numpy(dtype=np.float32)
        if np.isfinite(last_row).all():
            latest_x_list.append(last_row)
            latest_tickers.append(ticker)

        fdf["fwd_ret"] = fdf["Close"].shift(-horizon_days) / fdf["Close"] - 1.0
        fdf["spy_fwd"] = fdf["Date"].map(spy_fwd_map)
        fdf["excess"] = (fdf["fwd_ret"] - fdf["spy_fwd"]).clip(-0.75, 0.75)

        usable = fdf.iloc[warmup:].dropna(subset=["excess"])
        if usable.empty:
            continue

        tr_mask = usable["Date"] <= max_train_date
        va_mask = usable["Date"] >= min_val_date

        if tr_mask.any():
            train_x_list.append(usable.loc[tr_mask, feat_cols].to_numpy(dtype=np.float32))
            train_y_list.append(usable.loc[tr_mask, "excess"].to_numpy(dtype=np.float32))
        if va_mask.any():
            val_x_list.append(usable.loc[va_mask, feat_cols].to_numpy(dtype=np.float32))
            val_y_list.append(usable.loc[va_mask, "excess"].to_numpy(dtype=np.float32))
            val_dates.extend(usable.loc[va_mask, "Date"].dt.strftime("%Y-%m-%d").tolist())
            val_tickers.extend([ticker] * int(va_mask.sum()))

    if not train_x_list or not val_x_list:
        raise ValueError("Empty train or val split after causal embargo")

    train_x_raw = np.concatenate(train_x_list, axis=0)
    train_y = torch.from_numpy(np.concatenate(train_y_list, axis=0))
    val_x_raw = np.concatenate(val_x_list, axis=0)
    val_y = torch.from_numpy(np.concatenate(val_y_list, axis=0))
    latest_x_raw = np.stack(latest_x_list, axis=0) if latest_x_list else np.zeros((0, NUM_FEATURES), dtype=np.float32)

    # Fit standardization strictly on train_x (zero val leakage)
    mean = train_x_raw.mean(axis=0, keepdims=True)
    std = np.where(train_x_raw.std(axis=0, keepdims=True) > 1e-6, train_x_raw.std(axis=0, keepdims=True), 1.0)

    train_x = torch.from_numpy(((train_x_raw - mean) / std).astype(np.float32))
    val_x = torch.from_numpy(((val_x_raw - mean) / std).astype(np.float32))
    latest_x = torch.from_numpy(((latest_x_raw - mean) / std).astype(np.float32))

    return {
        "train_x": train_x,
        "train_y": train_y,
        "val_x": val_x,
        "val_y": val_y,
        "val_dates": val_dates,
        "val_tickers": val_tickers,
        "latest_x": latest_x,
        "latest_tickers": latest_tickers,
        "mean": torch.from_numpy(mean.astype(np.float32)),
        "std": torch.from_numpy(std.astype(np.float32)),
        "max_train_date": pd.Timestamp(max_train_date).strftime("%Y-%m-%d"),
        "min_val_date": pd.Timestamp(min_val_date).strftime("%Y-%m-%d"),
        "num_tickers": len(latest_tickers),
    }


def make_dataloader(dataset: dict[str, Any], split: str = "train", batch_size: int = 512, device: str = "cpu"):
    """Infinite shuffled batch generator (Karpathy make_dataloader pattern)."""
    x = dataset[f"{split}_x"]
    y = dataset[f"{split}_y"]
    n = x.shape[0]
    epoch = 0
    while True:
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            yield x[idx].to(device), y[idx].to(device), epoch
        epoch += 1


@torch.no_grad()
def evaluate_score(
    model: torch.nn.Module,
    dataset: dict[str, Any],
    device: str = "cpu",
    top_k: int = 10,
) -> dict[str, Any]:
    """Evaluate PyTorch model strictly out-of-sample on validation split vs. SPY."""
    model.eval()
    val_x = dataset["val_x"].to(device)
    val_y = dataset["val_y"].cpu().numpy()
    val_dates = dataset["val_dates"]

    preds = []
    for i in range(0, val_x.shape[0], 4096):
        out = model(val_x[i : i + 4096]).squeeze(-1).detach().cpu().numpy()
        preds.append(out)
    pred_arr = np.concatenate(preds, axis=0)

    by_date: dict[str, list[tuple[float, float]]] = {}
    for d, p, actual_ex in zip(val_dates, pred_arr, val_y):
        by_date.setdefault(d, []).append((float(p), float(actual_ex)))

    # Sample every HORIZON_DAYS-th date to avoid overlapping-window autocorrelation
    sorted_dates = sorted(by_date.keys())[:: max(1, HORIZON_DAYS // 2)]
    period_excess: list[float] = []
    for d in sorted_dates:
        rows = sorted(by_date[d], key=lambda t: t[0], reverse=True)
        # Pick top_k stocks with positive predicted excess return; otherwise stay in SPY (0 excess)
        pos = [ex for p, ex in rows[:top_k] if p > 0.0]
        if pos:
            period_excess.append(sum(pos) / len(pos) * 100.0)
        else:
            period_excess.append(0.0)

    samples = len(period_excess)
    if samples == 0:
        return {"val_score": -999.0, "val_excess_pct": 0.0, "beat_spy_rate": 0.0, "max_drawdown_pct": 0.0, "samples": 0}

    mean_excess = sum(period_excess) / samples
    beat_rate = sum(1 for x in period_excess if x > 0) / samples * 100.0
    worst_dd = abs(min(0.0, min(period_excess)))
    val_score = mean_excess + 0.1 * (beat_rate - 50.0) - 0.25 * max(0.0, worst_dd - 10.0)

    return {
        "val_score": round(val_score, 4),
        "val_excess_pct": round(mean_excess, 3),
        "beat_spy_rate": round(beat_rate, 1),
        "max_drawdown_pct": round(worst_dd, 2),
        "samples": samples,
    }


def prepare_all(period: str = "5y", max_tickers: int | None = None) -> Path:
    """Download Russell 1000 + ETFs, build causal dataset, and save to data/cache/dataset.pt."""
    tickers = load_russell1000_tickers()
    if max_tickers is not None:
        tickers = list(dict.fromkeys([*tickers[:max_tickers], "SPY"]))
    print(f"Downloading market data for {len(tickers)} tickers ({period})...")
    frames = download_market_frames(tickers, period=period)
    print(f"Downloaded {len(frames)} valid ticker series. Building causal dataset...")
    ds = build_dataset_from_frames(frames)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(ds, DATASET_PATH)
    print(
        f"Saved {DATASET_PATH}: train={ds['train_x'].shape[0]:,}, val={ds['val_x'].shape[0]:,}, "
        f"tickers={ds['num_tickers']}, train<={ds['max_train_date']}, val>={ds['min_val_date']}"
    )
    return DATASET_PATH


if __name__ == "__main__":
    prepare_all()

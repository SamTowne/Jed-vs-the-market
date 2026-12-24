"""
Jed vs. The Market — Mutable Quantitative Strategy Engine (train.py).

This is the single mutable surface for Jed's autoresearch loop. Everything tactical and
strategic lives here: hyperparameters, factor signals, market-regime detection, universe
filtering, risk-budget sizing, SPY/defensive ETF rotation, and cash management.

Constraint: Must remain pure-math/pandas/numpy (no network/filesystem I/O) and expose:
  - STRATEGY_NAME: str
  - STRATEGY_HYPOTHESIS: str
  - target_weights(history_by_ticker, fundamentals_by_ticker, as_of_date) -> dict[str, float]
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Any

import pandas as pd

STRATEGY_NAME = "Multi-Factor Regime & Risk-Parity Alpha v2"
STRATEGY_HYPOTHESIS = (
    "Combine multi-horizon trend/momentum (20d/60d/120d), EMA alignment, RSI/z-score "
    "mean-reversion, relative strength vs SPY, and fundamental quality/FCF yield; modulate "
    "equity exposure via SPY trend & breadth regime detection and size positions by inverse volatility."
)

# ---------------------------------------------------------------------------
# Strategy Configuration (Hyperparameters)
# ---------------------------------------------------------------------------

@dataclass
class StrategyConfig:
    # Lookback windows (trading days)
    mom_short_days: int = 20
    mom_med_days: int = 60
    mom_long_days: int = 120
    ema_fast: int = 20
    ema_slow: int = 50
    sma_regime: int = 200
    vol_lookback: int = 30
    rsi_lookback: int = 14
    drawdown_lookback: int = 60

    # Factor weights in composite alpha score
    w_mom_med: float = 0.90
    w_mom_long: float = 0.50
    w_rel_strength: float = 0.85
    w_ema_trend: float = 0.45
    w_mean_reversion: float = 0.25
    w_fcf_yield: float = 1.60
    w_quality: float = 0.55
    w_value_pe: float = 0.30
    w_vol_penalty: float = 0.40
    w_drawdown_penalty: float = 0.35

    # Regime detection thresholds
    regime_vol_high: float = 0.26
    regime_vol_extreme: float = 0.38
    regime_breadth_low: float = 0.35
    risk_on_equity_budget: float = 1.00
    caution_equity_budget: float = 0.70
    risk_off_equity_budget: float = 0.35

    # Portfolio construction & risk limits
    max_positions: int = 5
    min_score_threshold: float = 0.02
    max_single_weight: float = 0.35
    min_position_weight: float = 0.04
    use_inverse_vol_sizing: bool = True
    conviction_tilt: float = 0.65
    spy_core_floor: float = 0.15
    spy_defensive_allocation: float = 0.25
    defensive_etfs: tuple[str, ...] = ("SPY", "TLT", "GLD", "XLV", "XLP")
    min_history_days: int = 30


DEFAULT_CONFIG = StrategyConfig()


# ---------------------------------------------------------------------------
# Safe Math & Time-Series Primitives
# ---------------------------------------------------------------------------

def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _pct_return(close: pd.Series, days: int) -> float:
    if len(close) <= days or days <= 0:
        return 0.0
    p0 = _safe_float(close.iloc[-days - 1], 0.0)
    p1 = _safe_float(close.iloc[-1], 0.0)
    if p0 <= 0.0 or p1 <= 0.0:
        return 0.0
    return (p1 - p0) / p0


def _sma(close: pd.Series, window: int) -> float:
    if close.empty:
        return 0.0
    w = min(window, len(close))
    return _safe_float(close.tail(w).mean(), 0.0)


def _ema(close: pd.Series, span: int) -> float:
    if close.empty:
        return 0.0
    return _safe_float(close.ewm(span=max(2, span), adjust=False).mean().iloc[-1], 0.0)


def _annualized_vol(close: pd.Series, days: int) -> float:
    if len(close) < 5:
        return 0.25
    w = min(days, len(close) - 1)
    rets = close.tail(w + 1).pct_change().dropna()
    if rets.empty:
        return 0.25
    vol = _safe_float(rets.std(), 0.0) * math.sqrt(252.0)
    return _clamp(vol, 0.05, 1.50) if vol > 0 else 0.25


def _rolling_drawdown(close: pd.Series, days: int) -> float:
    if close.empty:
        return 0.0
    w = min(days, len(close))
    sub = close.tail(w)
    peak = _safe_float(sub.max(), 0.0)
    curr = _safe_float(sub.iloc[-1], 0.0)
    if peak <= 0.0:
        return 0.0
    return max(0.0, (peak - curr) / peak)


def _rsi(close: pd.Series, period: int = 14) -> float:
    if len(close) < period + 2:
        return 50.0
    delta = close.diff().dropna().tail(period * 2)
    gains = delta.clip(lower=0.0).ewm(alpha=1.0 / period, adjust=False).mean()
    losses = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / period, adjust=False).mean()
    avg_gain = _safe_float(gains.iloc[-1], 0.0)
    avg_loss = _safe_float(losses.iloc[-1], 0.0)
    if avg_loss <= 1e-12:
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def _zscore_from_mean(close: pd.Series, window: int = 20) -> float:
    if len(close) < max(5, window):
        return 0.0
    sub = close.tail(window)
    mu = _safe_float(sub.mean(), 0.0)
    sd = _safe_float(sub.std(), 0.0)
    curr = _safe_float(sub.iloc[-1], 0.0)
    if sd <= 1e-9:
        return 0.0
    return _clamp((curr - mu) / sd, -3.0, 3.0)


# ---------------------------------------------------------------------------
# Technical & Cross-Sectional Factor Library
# ---------------------------------------------------------------------------

def compute_technical_factors(
    hist: pd.DataFrame,
    spy_hist: pd.DataFrame | None,
    cfg: StrategyConfig = DEFAULT_CONFIG,
) -> dict[str, float]:
    """Extract strictly causal technical factors using only history <= as_of_date."""
    close = hist["Close"].astype(float)
    price = _safe_float(close.iloc[-1], 0.0)

    mom_short = _pct_return(close, min(cfg.mom_short_days, max(1, len(close) - 1)))
    mom_med = _pct_return(close, min(cfg.mom_med_days, max(1, len(close) - 1)))
    mom_long = _pct_return(close, min(cfg.mom_long_days, max(1, len(close) - 1)))

    ema_f = _ema(close, cfg.ema_fast)
    ema_s = _ema(close, cfg.ema_slow)
    ema_spread = ((ema_f - ema_s) / ema_s) if ema_s > 0 else 0.0

    sma_200 = _sma(close, cfg.sma_regime)
    above_200 = ((price - sma_200) / sma_200) if sma_200 > 0 else 0.0

    vol = _annualized_vol(close, cfg.vol_lookback)
    dd = _rolling_drawdown(close, cfg.drawdown_lookback)
    rsi_val = _rsi(close, cfg.rsi_lookback)
    z20 = _zscore_from_mean(close, cfg.mom_short_days)

    # Mean-reversion signal: reward oversold pullbacks inside uptrends, penalize parabolic spikes
    rsi_signal = _clamp((50.0 - rsi_val) / 50.0, -0.5, 0.5)
    mr_signal = (0.5 * rsi_signal) - (0.15 * z20)

    spy_mom_med = 0.0
    spy_mom_short = 0.0
    if spy_hist is not None and not spy_hist.empty and len(spy_hist) > 10:
        spy_close = spy_hist["Close"].astype(float)
        spy_mom_med = _pct_return(spy_close, min(cfg.mom_med_days, max(1, len(spy_close) - 1)))
        spy_mom_short = _pct_return(spy_close, min(cfg.mom_short_days, max(1, len(spy_close) - 1)))

    rel_strength_med = mom_med - spy_mom_med
    rel_strength_short = mom_short - spy_mom_short
    rel_strength = (0.7 * rel_strength_med) + (0.3 * rel_strength_short)

    # Risk-adjusted momentum (Sharpe-like)
    sharpe_mom = mom_med / max(vol, 0.10)

    return {
        "price": price,
        "mom_short": mom_short,
        "mom_med": mom_med,
        "mom_long": mom_long,
        "ema_spread": _clamp(ema_spread, -0.25, 0.25),
        "above_200": _clamp(above_200, -0.40, 0.60),
        "vol": vol,
        "drawdown": dd,
        "rsi": rsi_val,
        "mean_reversion": mr_signal,
        "rel_strength": _clamp(rel_strength, -0.50, 0.80),
        "sharpe_mom": _clamp(sharpe_mom, -2.0, 3.0),
    }


# ---------------------------------------------------------------------------
# Fundamental Quality & Valuation Factor Library
# ---------------------------------------------------------------------------

def compute_fundamental_factors(fund: dict[str, Any]) -> dict[str, float]:
    """Compute bounded FCF yield, profitability quality, growth, and valuation factors."""
    if not fund:
        return {"fcf_yield": 0.0, "quality": 0.0, "value_pe": 0.0, "has_fundamentals": 0.0}

    fcf = _safe_float(fund.get("freeCashflow"), 0.0)
    mcap = _safe_float(fund.get("marketCap"), 0.0)
    fcf_yield = _clamp(fcf / mcap, -0.10, 0.15) if mcap > 0 else 0.0

    margins = _clamp(_safe_float(fund.get("profitMargins"), 0.0), -0.30, 0.60)
    rev_growth = _clamp(_safe_float(fund.get("revenueGrowth"), 0.0), -0.40, 0.80)
    roe = _clamp(_safe_float(fund.get("returnOnEquity"), 0.0), -0.30, 0.60)
    debt_eq = _safe_float(fund.get("debtToEquity"), 0.0)
    leverage_pen = _clamp((debt_eq - 120.0) / 400.0, 0.0, 0.25) if debt_eq > 120.0 else 0.0

    quality = (0.45 * margins) + (0.35 * rev_growth) + (0.20 * roe) - leverage_pen

    fwd_pe = _safe_float(fund.get("forwardPE"), 0.0)
    if 3.0 <= fwd_pe <= 120.0:
        # Earnings yield centered around 4% (PE=25)
        earnings_yield = (1.0 / fwd_pe) - 0.04
        value_pe = _clamp(earnings_yield * 2.5, -0.15, 0.20)
    else:
        value_pe = 0.0

    return {
        "fcf_yield": fcf_yield,
        "quality": quality,
        "value_pe": value_pe,
        "has_fundamentals": 1.0,
    }


# ---------------------------------------------------------------------------
# Market Regime & Breadth Detector
# ---------------------------------------------------------------------------

def detect_market_regime(
    history_by_ticker: dict[str, pd.DataFrame],
    cfg: StrategyConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """
    Classify the current market environment into:
      - 'risk_on'  : SPY in uptrend, low/moderate vol, healthy breadth
      - 'caution'  : mixed trend, elevated vol, or weak breadth
      - 'risk_off' : SPY downtrend + high vol or broad selloff
    """
    spy_hist = history_by_ticker.get("SPY")
    spy_trend_ok = True
    spy_vol = 0.16
    spy_mom_20 = 0.0

    if spy_hist is not None and not spy_hist.empty and len(spy_hist) >= 20:
        spy_close = spy_hist["Close"].astype(float)
        spy_px = _safe_float(spy_close.iloc[-1], 0.0)
        spy_sma = _sma(spy_close, cfg.sma_regime)
        spy_ema_f = _ema(spy_close, cfg.ema_fast)
        spy_ema_s = _ema(spy_close, cfg.ema_slow)
        spy_trend_ok = (spy_px >= spy_sma * 0.99) and (spy_ema_f >= spy_ema_s * 0.985)
        spy_vol = _annualized_vol(spy_close, cfg.vol_lookback)
        spy_mom_20 = _pct_return(spy_close, min(cfg.mom_short_days, len(spy_close) - 1))

    # Universe breadth: fraction of non-SPY tickers trading above their 50d EMA
    above_count = 0
    total_count = 0
    for t, df in history_by_ticker.items():
        if t == "SPY" or df is None or df.empty or len(df) < 20:
            continue
        c = df["Close"].astype(float)
        if _safe_float(c.iloc[-1], 0.0) >= _ema(c, cfg.ema_slow):
            above_count += 1
        total_count += 1
    breadth = (above_count / total_count) if total_count > 0 else 0.5

    if spy_vol >= cfg.regime_vol_extreme or (not spy_trend_ok and spy_mom_20 < -0.04):
        regime = "risk_off"
        equity_budget = cfg.risk_off_equity_budget
    elif (not spy_trend_ok) or spy_vol >= cfg.regime_vol_high or breadth < cfg.regime_breadth_low:
        regime = "caution"
        equity_budget = cfg.caution_equity_budget
    else:
        regime = "risk_on"
        equity_budget = cfg.risk_on_equity_budget

    return {
        "regime": regime,
        "equity_budget": equity_budget,
        "spy_trend_ok": spy_trend_ok,
        "spy_vol": round(spy_vol, 4),
        "breadth": round(breadth, 3),
    }


# ---------------------------------------------------------------------------
# Composite Alpha Scoring & Portfolio Construction
# ---------------------------------------------------------------------------

def score_ticker(
    ticker: str,
    hist: pd.DataFrame,
    spy_hist: pd.DataFrame | None,
    fund: dict[str, Any],
    cfg: StrategyConfig = DEFAULT_CONFIG,
) -> dict[str, float]:
    """Return full factor breakdown and composite score for a single ticker."""
    if hist is None or hist.empty or len(hist) < cfg.min_history_days:
        return {"score": -999.0, "vol": 0.30}

    tech = compute_technical_factors(hist, spy_hist, cfg)
    fnd = compute_fundamental_factors(fund)

    score = (
        cfg.w_mom_med * tech["mom_med"]
        + cfg.w_mom_long * tech["mom_long"]
        + cfg.w_rel_strength * tech["rel_strength"]
        + cfg.w_ema_trend * tech["ema_spread"]
        + cfg.w_mean_reversion * tech["mean_reversion"]
        + cfg.w_fcf_yield * fnd["fcf_yield"]
        + cfg.w_quality * fnd["quality"]
        + cfg.w_value_pe * fnd["value_pe"]
        - cfg.w_vol_penalty * max(0.0, tech["vol"] - 0.15)
        - cfg.w_drawdown_penalty * tech["drawdown"]
    )

    return {
        "score": score,
        "vol": tech["vol"],
        "mom_med": tech["mom_med"],
        "rel_strength": tech["rel_strength"],
        "fcf_yield": fnd["fcf_yield"],
        "quality": fnd["quality"],
    }


def optimize_weights(
    candidates: list[tuple[float, str, float]],
    equity_budget: float,
    regime: str,
    has_spy: bool,
    available_defensive: list[str],
    cfg: StrategyConfig = DEFAULT_CONFIG,
) -> dict[str, float]:
    """
    Convert ranked (score, ticker, vol) candidates into risk-budgeted target weights.
    Respects single-position caps, inverse-vol sizing, and regime cash/SPY buffers.
    """
    if equity_budget <= 0.01:
        return {}

    picks = candidates[: cfg.max_positions]
    if not picks:
        if has_spy and regime != "risk_off":
            return {"SPY": round(min(cfg.spy_defensive_allocation, equity_budget), 4)}
        if available_defensive:
            per = round(min(cfg.spy_defensive_allocation, equity_budget) / len(available_defensive), 4)
            return {t: per for t in available_defensive if per >= 0.01}
        return {}

    # Reserve optional SPY core floor in risk_on / caution regimes if SPY is available
    spy_alloc = 0.0
    if has_spy and regime in {"risk_on", "caution"} and cfg.spy_core_floor > 0:
        spy_alloc = min(cfg.spy_core_floor, equity_budget * 0.4)

    stock_budget = max(0.0, equity_budget - spy_alloc)

    raw_scores: dict[str, float] = {}
    for score, ticker, vol in picks:
        conviction = max(0.01, score) ** cfg.conviction_tilt
        inv_vol = (1.0 / max(vol, 0.10)) if cfg.use_inverse_vol_sizing else 1.0
        raw_scores[ticker] = conviction * inv_vol

    total_raw = sum(raw_scores.values())
    if total_raw <= 0.0:
        return {"SPY": round(spy_alloc, 4)} if spy_alloc > 0 else {}

    weights: dict[str, float] = {}
    for ticker, raw in raw_scores.items():
        w = stock_budget * (raw / total_raw)
        w = min(w, cfg.max_single_weight)
        if w >= cfg.min_position_weight:
            weights[ticker] = round(w, 4)

    # Re-allocate capped slack into SPY if available (without exceeding equity_budget)
    used = sum(weights.values())
    slack = max(0.0, equity_budget - used)
    if has_spy and (spy_alloc > 0 or slack > 0.02):
        spy_target = min(cfg.max_single_weight, max(spy_alloc, min(slack, cfg.spy_defensive_allocation)))
        if spy_target >= 0.01 and used + spy_target <= equity_budget + 1e-6:
            weights["SPY"] = round(weights.get("SPY", 0.0) + spy_target, 4)

    # Final safety normalization so sum(weights) <= equity_budget <= 1.0
    total_w = sum(weights.values())
    cap = min(1.0, equity_budget)
    if total_w > cap and total_w > 0:
        scale = cap / total_w
        weights = {k: round(v * scale, 4) for k, v in weights.items() if v * scale >= 0.005}

    return weights


def target_weights(
    history_by_ticker: dict[str, pd.DataFrame],
    fundamentals_by_ticker: dict[str, dict[str, Any]],
    as_of_date: pd.Timestamp,
    cfg: StrategyConfig = DEFAULT_CONFIG,
) -> dict[str, float]:
    """
    Main entry point required by src/eval_harness.py.
    Returns {ticker: weight} with 0 <= weight <= 1.0 and sum(weights) <= 1.0.
    """
    regime_info = detect_market_regime(history_by_ticker, cfg)
    spy_hist = history_by_ticker.get("SPY")
    has_spy = spy_hist is not None and not spy_hist.empty

    scored: list[tuple[float, str, float]] = []
    available_defensive: list[str] = []

    for ticker, hist in history_by_ticker.items():
        if ticker in cfg.defensive_etfs and ticker != "SPY":
            if hist is not None and not hist.empty and len(hist) >= cfg.min_history_days:
                available_defensive.append(ticker)
        if ticker == "SPY":
            continue
        metrics = score_ticker(
            ticker,
            hist,
            spy_hist,
            fundamentals_by_ticker.get(ticker, {}),
            cfg,
        )
        if metrics["score"] > cfg.min_score_threshold:
            scored.append((metrics["score"], ticker, metrics["vol"]))

    scored.sort(reverse=True)
    return optimize_weights(
        candidates=scored,
        equity_budget=regime_info["equity_budget"],
        regime=regime_info["regime"],
        has_spy=has_spy,
        available_defensive=available_defensive,
        cfg=cfg,
    )


def describe_strategy() -> dict[str, Any]:
    """Return strategy metadata and hyperparameters for logging/diagnostics."""
    return {
        "strategy_name": STRATEGY_NAME,
        "hypothesis": STRATEGY_HYPOTHESIS,
        "config": asdict(DEFAULT_CONFIG),
    }


# ---------------------------------------------------------------------------
# Standalone Diagnostic Runner (Karpathy-style stdout metrics)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import json
    from pathlib import Path
    from src.data_fetch import fetch_ticker_bundle
    from src.eval_harness import evaluate_strategy

    root = Path(__file__).resolve().parent.parent
    cfg_data = json.loads((root / "watchlist.json").read_text(encoding="utf-8"))
    data_dir = root / "data"
    sec_ua = cfg_data.get("sec_user_agent", "JedVsTheMarket/1.0 (research@example.com)")

    bundles = [fetch_ticker_bundle(t, sec_ua, data_dir) for t in cfg_data["tickers"]]
    spy_bundle = fetch_ticker_bundle("SPY", sec_ua, data_dir)
    res = evaluate_strategy(
        strategy_mod=__import__("strategies.active_strategy", fromlist=["target_weights"]),
        bundles=bundles,
        spy_history=spy_bundle.get("history"),
    )
    print("---")
    for k in ("valid", "score", "mean_excess_return_pct", "beat_spy_rate_pct", "max_drawdown_pct", "samples"):
        print(f"{k}: {res.get(k)}")

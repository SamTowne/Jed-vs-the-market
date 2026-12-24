"""Mutable strategy module for Jed's autoresearch loop (Karpathy train.py equivalent)."""

from __future__ import annotations

import math
import pandas as pd

STRATEGY_NAME = "Multi-Factor Value, Momentum & SPY-Regime v1"
STRATEGY_HYPOTHESIS = (
    "Combine 60d momentum, 20d mean-reversion, relative strength vs SPY, realized volatility penalty, "
    "and FCF yield; rotate leftover or risk-off capital into SPY or cash."
)

# Tunable hyperparameters (autoresearch may modify these or the signal logic below)
MOMENTUM_LOOKBACK = 60
REVERSION_LOOKBACK = 20
VOL_LOOKBACK = 30
MAX_POSITIONS = 4
MIN_SCORE_THRESHOLD = 0.0
SPY_FALLBACK_WEIGHT = 0.25


def _pct_return(series: pd.Series, days: int) -> float:
    if len(series) <= days:
        return 0.0
    p0 = float(series.iloc[-days - 1])
    p1 = float(series.iloc[-1])
    if p0 <= 0 or not math.isfinite(p0) or not math.isfinite(p1):
        return 0.0
    return (p1 - p0) / p0


def _annualized_vol(series: pd.Series, days: int) -> float:
    if len(series) < max(5, days):
        return 0.25
    rets = series.tail(days).pct_change().dropna()
    if rets.empty:
        return 0.25
    vol = float(rets.std()) * (252.0 ** 0.5)
    return vol if math.isfinite(vol) and vol > 0 else 0.25


def score_ticker(
    ticker: str,
    hist: pd.DataFrame,
    spy_hist: pd.DataFrame | None,
    fund: dict,
) -> float:
    """Compute composite multi-factor score using only historical data <= as_of_date."""
    if hist is None or hist.empty or len(hist) < 30:
        return -999.0
    close = hist["Close"].astype(float)
    mom_60 = _pct_return(close, min(MOMENTUM_LOOKBACK, len(close) - 1))
    rev_20 = -_pct_return(close, min(REVERSION_LOOKBACK, len(close) - 1)) * 0.25
    vol_30 = _annualized_vol(close, min(VOL_LOOKBACK, len(close) - 1))

    spy_mom = 0.0
    if spy_hist is not None and not spy_hist.empty and len(spy_hist) > 10:
        spy_close = spy_hist["Close"].astype(float)
        spy_mom = _pct_return(spy_close, min(MOMENTUM_LOOKBACK, len(spy_close) - 1))
    rel_strength = mom_60 - spy_mom

    fcf = float(fund.get("freeCashflow") or 0.0)
    mcap = float(fund.get("marketCap") or 0.0)
    fcf_yield = (fcf / mcap) if (mcap > 0 and math.isfinite(fcf / mcap)) else 0.0

    # Composite score: momentum + relative strength + FCF yield + mild mean-reversion - volatility penalty
    return (1.2 * mom_60) + (0.8 * rel_strength) + (1.5 * fcf_yield) + rev_20 - (0.35 * vol_30)


def target_weights(
    history_by_ticker: dict[str, pd.DataFrame],
    fundamentals_by_ticker: dict[str, dict],
    as_of_date: pd.Timestamp,
) -> dict[str, float]:
    """Return target portfolio weights (0 <= sum <= 1.0); remainder stays in cash."""
    spy_hist = history_by_ticker.get("SPY")
    scored: list[tuple[float, str]] = []
    for ticker, hist in history_by_ticker.items():
        if ticker == "SPY":
            continue
        s = score_ticker(ticker, hist, spy_hist, fundamentals_by_ticker.get(ticker, {}))
        if s > MIN_SCORE_THRESHOLD:
            scored.append((s, ticker))

    scored.sort(reverse=True)
    picks = scored[:MAX_POSITIONS]

    if not picks:
        return {"SPY": SPY_FALLBACK_WEIGHT} if spy_hist is not None and not spy_hist.empty else {}

    total_score = sum(max(0.01, s) for s, _ in picks)
    equity_budget = 1.0 - (0.15 if len(picks) < 2 else 0.0)
    weights: dict[str, float] = {}
    for s, ticker in picks:
        weights[ticker] = round(equity_budget * (max(0.01, s) / total_score), 4)

    if spy_hist is not None and not spy_hist.empty and sum(weights.values()) < 0.99:
        leftover = round(min(SPY_FALLBACK_WEIGHT, 1.0 - sum(weights.values())), 4)
        if leftover > 0.01:
            weights["SPY"] = leftover
    return weights

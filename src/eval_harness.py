"""Locked walk-forward evaluation harness (no-lookahead ground truth vs. SPY)."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd


def _price_at_or_before(hist: pd.DataFrame, target_date: pd.Timestamp) -> float | None:
    if hist is None or hist.empty:
        return None
    sub = hist[hist["Date"] <= target_date]
    if sub.empty:
        return None
    px = float(sub["Close"].iloc[-1])
    return px if px > 0 and math.isfinite(px) else None


def _rolling_origins(
    first_dt: pd.Timestamp,
    last_dt: pd.Timestamp,
    horizon_days: int,
    step_days: int,
    min_prior_days: int,
) -> list[pd.Timestamp]:
    latest_origin = last_dt - pd.Timedelta(days=horizon_days)
    earliest_origin = first_dt + pd.Timedelta(days=min_prior_days)
    if latest_origin < earliest_origin:
        if latest_origin >= first_dt:
            return [latest_origin]
        return []
    origins: list[pd.Timestamp] = []
    cur = latest_origin
    while cur >= earliest_origin:
        origins.append(cur)
        cur = cur - pd.Timedelta(days=step_days)
    origins.reverse()
    return origins


def _validate_weights(weights: Any) -> tuple[bool, str]:
    if not isinstance(weights, dict):
        return False, "target_weights must return a dict[str, float]"
    total = 0.0
    for ticker, w in weights.items():
        if not isinstance(ticker, str) or not ticker.strip():
            return False, f"Invalid ticker key: {ticker!r}"
        if not isinstance(w, (int, float)) or not math.isfinite(float(w)):
            return False, f"Non-finite weight for {ticker}: {w!r}"
        wf = float(w)
        if wf < 0.0 or wf > 1.0:
            return False, f"Weight out of [0, 1] for {ticker}: {wf}"
        total += wf
    if total > 1.0 + 1e-6:
        return False, f"Total weight {total:.4f} exceeds 1.0"
    return True, ""


def evaluate_strategy(
    strategy_mod: Any,
    bundles: list[dict],
    spy_history: pd.DataFrame,
    horizon_days: int = 90,
    step_days: int = 30,
    min_prior_days: int = 120,
    min_samples: int = 3,
) -> dict[str, Any]:
    """Evaluate a strategy module strictly out-of-sample against SPY with zero lookahead."""
    strat_name = getattr(strategy_mod, "STRATEGY_NAME", "Unnamed Strategy")
    hypothesis = getattr(strategy_mod, "STRATEGY_HYPOTHESIS", "")
    target_fn = getattr(strategy_mod, "target_weights", None)
    if not callable(target_fn):
        return {
            "valid": False,
            "strategy_name": strat_name,
            "hypothesis": hypothesis,
            "error": "Missing callable target_weights(history_by_ticker, fundamentals_by_ticker, as_of_date)",
            "score": -999.0,
            "samples": 0,
        }

    if spy_history is None or spy_history.empty:
        return {
            "valid": False,
            "strategy_name": strat_name,
            "hypothesis": hypothesis,
            "error": "Missing SPY benchmark history",
            "score": -999.0,
            "samples": 0,
        }

    spy_sorted = spy_history.copy()
    spy_sorted["Date"] = pd.to_datetime(spy_sorted["Date"]).dt.normalize()
    spy_sorted = spy_sorted.sort_values("Date").reset_index(drop=True)

    full_histories: dict[str, pd.DataFrame] = {"SPY": spy_sorted}
    fundamentals: dict[str, dict] = {}
    for b in bundles:
        t = str(b.get("ticker", "")).upper().strip()
        if not t:
            continue
        fundamentals[t] = dict(b.get("fundamentals") or {})
        hist = b.get("history")
        if hist is not None and not hist.empty:
            df = hist.copy()
            df["Date"] = pd.to_datetime(df["Date"]).dt.normalize()
            full_histories[t] = df.sort_values("Date").reset_index(drop=True)

    first_dt = pd.Timestamp(spy_sorted["Date"].iloc[0]).normalize()
    last_dt = pd.Timestamp(spy_sorted["Date"].iloc[-1]).normalize()
    origins = _rolling_origins(first_dt, last_dt, horizon_days, step_days, min_prior_days)

    excess_returns: list[float] = []
    port_returns: list[float] = []
    spy_returns: list[float] = []
    beats = 0

    for origin in origins:
        eval_date = origin + pd.Timedelta(days=horizon_days)
        spy_p0 = _price_at_or_before(spy_sorted, origin)
        spy_p1 = _price_at_or_before(spy_sorted, eval_date)
        if not spy_p0 or not spy_p1:
            continue
        spy_ret = (spy_p1 - spy_p0) / spy_p0

        # Strictly slice histories to Date <= origin (zero lookahead)
        sliced = {
            t: df[df["Date"] <= origin].copy()
            for t, df in full_histories.items()
        }
        try:
            raw_weights = target_fn(sliced, fundamentals, origin)
        except Exception as exc:
            return {
                "valid": False,
                "strategy_name": strat_name,
                "hypothesis": hypothesis,
                "error": f"Strategy raised {type(exc).__name__}: {exc}",
                "score": -999.0,
                "samples": len(excess_returns),
            }

        ok, err = _validate_weights(raw_weights)
        if not ok:
            return {
                "valid": False,
                "strategy_name": strat_name,
                "hypothesis": hypothesis,
                "error": err,
                "score": -999.0,
                "samples": len(excess_returns),
            }

        port_ret = 0.0
        for ticker, w in raw_weights.items():
            wf = float(w)
            if wf <= 0.0:
                continue
            t_up = ticker.upper().strip()
            t_hist = full_histories.get(t_up)
            if t_hist is None:
                return {
                    "valid": False,
                    "strategy_name": strat_name,
                    "hypothesis": hypothesis,
                    "error": f"Unknown ticker in weights: {t_up}",
                    "score": -999.0,
                    "samples": len(excess_returns),
                }
            p0 = _price_at_or_before(t_hist, origin)
            p1 = _price_at_or_before(t_hist, eval_date)
            if not p0 or not p1:
                continue
            port_ret += wf * ((p1 - p0) / p0)

        excess = port_ret - spy_ret
        excess_returns.append(excess * 100.0)
        port_returns.append(port_ret * 100.0)
        spy_returns.append(spy_ret * 100.0)
        if excess > 0:
            beats += 1

    samples = len(excess_returns)
    if samples < min_samples:
        return {
            "valid": False,
            "strategy_name": strat_name,
            "hypothesis": hypothesis,
            "error": f"Insufficient out-of-sample windows ({samples} < {min_samples})",
            "score": -999.0,
            "samples": samples,
        }

    mean_excess = sum(excess_returns) / samples
    mean_port = sum(port_returns) / samples
    mean_spy = sum(spy_returns) / samples
    beat_rate = (beats / samples) * 100.0
    worst_loss = min(0.0, min(port_returns))
    max_drawdown_pct = abs(worst_loss)
    score = mean_excess + 0.1 * (beat_rate - 50.0) - 0.25 * max(0.0, max_drawdown_pct - 15.0)

    return {
        "valid": True,
        "strategy_name": strat_name,
        "hypothesis": hypothesis,
        "samples": samples,
        "mean_port_return_pct": round(mean_port, 2),
        "mean_spy_return_pct": round(mean_spy, 2),
        "mean_excess_return_pct": round(mean_excess, 2),
        "beat_spy_rate_pct": round(beat_rate, 1),
        "max_drawdown_pct": round(max_drawdown_pct, 2),
        "score": round(score, 3),
    }


if __name__ == "__main__":
    import json
    from pathlib import Path
    import train as active_train
    from src.data_fetch import fetch_ticker_bundle

    root = Path(__file__).resolve().parent.parent
    cfg_path = root / "config.json"
    cfg_data = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    data_dir = root / "data"
    sec_ua = cfg_data.get("sec_user_agent", "JedVsTheMarket/1.0 (research@example.com)")

    universe = active_train.get_universe() if hasattr(active_train, "get_universe") else ["NVDA", "GOOGL", "AMZN", "SPY"]
    bundles = [fetch_ticker_bundle(t, sec_ua, data_dir) for t in universe]
    spy_bundle = fetch_ticker_bundle("SPY", sec_ua, data_dir)
    res = evaluate_strategy(active_train, bundles=bundles, spy_history=spy_bundle.get("history"))
    loc = len((root / "train.py").read_text(encoding="utf-8").splitlines()) if (root / "train.py").exists() else 0
    print("---")
    for k in ("valid", "score", "mean_excess_return_pct", "beat_spy_rate_pct", "max_drawdown_pct", "samples"):
        print(f"{k}: {res.get(k)}")
    print(f"loc: {loc}")

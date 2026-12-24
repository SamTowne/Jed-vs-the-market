import types
import pandas as pd

from src.eval_harness import evaluate_strategy


def _make_history(start: str, periods: int, start_price: float, daily_ret: float) -> pd.DataFrame:
    dates = pd.date_range(start=start, periods=periods, freq="B")
    prices = [start_price * ((1.0 + daily_ret) ** i) for i in range(periods)]
    return pd.DataFrame({"Date": dates, "Close": prices})


def _make_strategy(fn, name="TestStrat", hypothesis="Test hypothesis"):
    mod = types.SimpleNamespace(
        STRATEGY_NAME=name,
        STRATEGY_HYPOTHESIS=hypothesis,
        target_weights=fn,
    )
    return mod


def test_eval_harness_enforces_no_lookahead_and_scores_against_spy():
    spy_hist = _make_history("2025-01-01", 320, 400.0, 0.0003)
    winner_hist = _make_history("2025-01-01", 320, 100.0, 0.0012)
    bundles = [
        {"ticker": "WIN", "history": winner_hist, "fundamentals": {}},
        {"ticker": "SPY", "history": spy_hist, "fundamentals": {}},
    ]

    observed_max_dates = []

    def strat_fn(history_by_ticker, fundamentals_by_ticker, as_of_date):
        for df in history_by_ticker.values():
            if not df.empty:
                observed_max_dates.append(pd.Timestamp(df["Date"].max()))
                assert pd.Timestamp(df["Date"].max()) <= pd.Timestamp(as_of_date)
        return {"WIN": 0.8, "SPY": 0.2}

    result = evaluate_strategy(
        _make_strategy(strat_fn),
        bundles=bundles,
        spy_history=spy_hist,
        horizon_days=60,
        step_days=30,
        min_prior_days=120,
        min_samples=2,
    )

    assert result["valid"] is True
    assert result["samples"] >= 2
    assert result["mean_excess_return_pct"] > 0.0
    assert result["beat_spy_rate_pct"] == 100.0
    assert observed_max_dates


def test_eval_harness_rejects_invalid_weights_and_exceptions():
    spy_hist = _make_history("2025-01-01", 320, 400.0, 0.0003)
    bundles = [{"ticker": "SPY", "history": spy_hist, "fundamentals": {}}]

    bad_sum = _make_strategy(lambda h, f, d: {"SPY": 1.5})
    res_sum = evaluate_strategy(bad_sum, bundles, spy_hist, horizon_days=60, step_days=30, min_prior_days=120, min_samples=2)
    assert res_sum["valid"] is False
    assert res_sum["score"] == -999.0

    bad_neg = _make_strategy(lambda h, f, d: {"SPY": -0.2})
    res_neg = evaluate_strategy(bad_neg, bundles, spy_hist, horizon_days=60, step_days=30, min_prior_days=120, min_samples=2)
    assert res_neg["valid"] is False

    def boom(h, f, d):
        raise RuntimeError("strategy crashed")

    res_err = evaluate_strategy(_make_strategy(boom), bundles, spy_hist, horizon_days=60, step_days=30, min_prior_days=120, min_samples=2)
    assert res_err["valid"] is False
    assert "crashed" in res_err["error"]

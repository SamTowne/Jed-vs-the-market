import pandas as pd

from src.eval_harness import evaluate_strategy
import train


def _make_history(start: str, periods: int, start_price: float, daily_ret: float) -> pd.DataFrame:
    dates = pd.date_range(start=start, periods=periods, freq="B")
    prices = [start_price * ((1.0 + daily_ret) ** i) for i in range(periods)]
    return pd.DataFrame({"Date": dates, "Close": prices})


def test_train_produces_valid_multi_factor_weights():
    spy_hist = _make_history("2025-01-01", 260, 400.0, 0.0003)
    nvda_hist = _make_history("2025-01-01", 260, 100.0, 0.0014)
    weak_hist = _make_history("2025-01-01", 260, 100.0, -0.0010)

    histories = {"SPY": spy_hist, "NVDA": nvda_hist, "WEAK": weak_hist}
    fundamentals = {
        "NVDA": {"freeCashflow": 50e9, "marketCap": 2e12, "forwardPE": 28.0, "profitMargins": 0.45, "revenueGrowth": 0.35},
        "WEAK": {"freeCashflow": -1e9, "marketCap": 50e9, "forwardPE": 80.0, "profitMargins": -0.05, "revenueGrowth": -0.10},
    }

    weights = train.target_weights(histories, fundamentals, pd.Timestamp("2025-12-30"))
    assert isinstance(weights, dict)
    assert all(0.0 <= w <= 1.0 for w in weights.values())
    assert sum(weights.values()) <= 1.0 + 1e-6
    assert weights.get("NVDA", 0.0) > weights.get("WEAK", 0.0)


def test_regime_detector_switches_risk_off_in_bear_market():
    bear_spy = _make_history("2025-01-01", 260, 500.0, -0.0020)
    weak_stock = _make_history("2025-01-01", 260, 100.0, -0.0025)
    histories = {"SPY": bear_spy, "WEAK": weak_stock}

    regime = train.detect_market_regime(histories, train.DEFAULT_CONFIG)
    assert regime["regime"] in {"risk_off", "caution"}
    assert regime["equity_budget"] < 1.0

    weights = train.target_weights(histories, {}, pd.Timestamp("2025-12-30"))
    assert sum(weights.values()) <= regime["equity_budget"] + 1e-4


def test_train_passes_eval_harness():
    spy_hist = _make_history("2025-01-01", 320, 400.0, 0.0003)
    nvda_hist = _make_history("2025-01-01", 320, 100.0, 0.0012)
    bundles = [
        {"ticker": "NVDA", "history": nvda_hist, "fundamentals": {"freeCashflow": 50e9, "marketCap": 2e12}},
        {"ticker": "SPY", "history": spy_hist, "fundamentals": {}},
    ]
    res = evaluate_strategy(train, bundles, spy_hist, horizon_days=60, step_days=30, min_prior_days=120, min_samples=2)
    assert res["valid"] is True
    assert res["samples"] >= 2

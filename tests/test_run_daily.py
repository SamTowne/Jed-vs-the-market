import json
from unittest.mock import MagicMock, patch

import pandas as pd

import run_daily


def test_should_publish_release_alerts_only_on_events():
    alert, reasons = run_daily.should_publish_release({"today_trades": [], "lead_changed": False}, "2026-12-23")
    assert alert is False and reasons == []

    alert, reasons = run_daily.should_publish_release({"today_trades": [{"ticker": "AMZN"}], "lead_changed": False}, "2026-12-23")
    assert alert is True and "trade" in reasons

    alert, reasons = run_daily.should_publish_release({"today_trades": [], "lead_changed": True}, "2026-12-24")
    assert alert is True and "lead_change" in reasons

    alert, reasons = run_daily.should_publish_release({"today_trades": [], "lead_changed": False}, "2026-12-27")
    assert alert is True and reasons == ["weekly_recap"]


def test_run_daily_main_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(run_daily, "ROOT", tmp_path)
    (tmp_path / "watchlist.json").write_text(json.dumps({
        "name": "Jed vs. The Market",
        "tickers": ["CCI"],
        "horizons_days": {"3m": 90, "6m": 180, "12m": 365, "3y": 1095},
        "llm": {"provider": "ollama", "model": "qwen3:8b", "base_url": "http://localhost:11434"},
    }))

    dates = pd.date_range(end=pd.Timestamp.now().normalize(), periods=500, freq="D")
    fake_bundle = {
        "ticker": "CCI", "name": "Crown Castle", "sector": "REIT", "industry": "Towers",
        "price": 90.0, "low_52w": 70.0, "high_52w": 100.0, "market_cap": 38e9,
        "ev_ebitda": 20.0, "fwd_pe": 25.0, "fcf": 1e9, "total_debt": 20e9,
        "total_cash": 100e6, "div_yield": 4.8, "op_margin": 0.45, "roe": 0.1,
        "summary": "Towers", "filings": [],
        "history": pd.DataFrame({"Date": dates, "Close": [85.0 + i * 0.01 for i in range(len(dates))]}),
    }

    with patch("sys.argv", ["run_daily.py"]), \
         patch.object(run_daily, "fetch_ticker_bundle", return_value=fake_bundle), \
         patch.object(run_daily, "fetch_benchmark_prices", return_value={"SPY": 500.0, "QQQ": 400.0, "DIA": 400.0}), \
         patch("src.autoresearch.call_llm", side_effect=RuntimeError("skip llm")), \
         patch("src.jed.call_llm", side_effect=RuntimeError("skip llm")), \
         patch("subprocess.run", return_value=MagicMock(returncode=0)):
        run_daily.main()

    assert (tmp_path / "data" / "predictions.jsonl").exists()
    assert (tmp_path / "data" / "jed_portfolio.json").exists()
    assert (tmp_path / "data" / "jed_log.jsonl").exists()
    assert (tmp_path / "README.md").exists()
    assert (tmp_path / "HOW_IT_WORKS.md").exists()
    assert (tmp_path / "docs" / "index.html").exists()
    assert (tmp_path / "docs" / "how-it-works.html").exists()
    assert (tmp_path / "out" / "weekly_recap.md").exists()

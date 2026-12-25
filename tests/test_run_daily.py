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
    (tmp_path / "config.json").write_text(json.dumps({
        "name": "Jed vs. The Market",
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

    with patch("sys.argv", ["run_daily.py", "--skip-prepare"]), \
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


def test_run_daily_uses_post_autoresearch_date_for_overnight_runs(tmp_path, monkeypatch):
    import datetime as dt
    import torch

    monkeypatch.setattr(run_daily, "ROOT", tmp_path)
    (tmp_path / "config.json").write_text(json.dumps({
        "name": "Jed vs. The Market",
        "horizons_days": {"3m": 90, "6m": 180, "12m": 365, "3y": 1095},
        "llm": {"provider": "ollama", "model": "qwen3:8b", "base_url": "http://localhost:11434"},
        "autoresearch": {"max_experiments": 2, "time_budget": 10},
    }))
    (tmp_path / "train.py").write_text(
        "STRATEGY_NAME = 'Dummy'\n"
        "def train_and_eval(dataset=None, time_budget=1.0, save_path=None): return {}\n"
        "def predict_weights_from_checkpoint(ckpt, x, tickers): return {'SPY': 1.0}\n",
        encoding="utf-8",
    )
    cache_dir = tmp_path / "data" / "cache"
    cache_dir.mkdir(parents=True)
    torch.save({"latest_x": torch.zeros((1, 16)), "latest_tickers": ["SPY"]}, cache_dir / "dataset.pt")
    (tmp_path / "data" / "model.pt").write_bytes(b"fake-checkpoint-bytes")

    current_day = {"d": dt.date(2026, 12, 24)}

    class FakeDate(dt.date):
        @classmethod
        def today(cls):
            return current_day["d"]

    def fake_autoresearch(**kwargs):
        assert kwargs["run_date"] == "2026-12-24"
        assert kwargs["max_experiments"] == 2
        assert kwargs["time_budget"] == 10
        current_day["d"] = dt.date(2026, 12, 25)
        return {"status": "discard", "research_note": "done", "incumbent": {"score": 1.0}}

    dates = pd.date_range(end=pd.Timestamp("2026-12-25"), periods=500, freq="D")
    fake_bundle = {
        "ticker": "SPY", "name": "SPDR S&P 500", "sector": "ETF", "industry": "Index",
        "price": 500.0, "low_52w": 400.0, "high_52w": 510.0, "market_cap": 1e12,
        "ev_ebitda": 0.0, "fwd_pe": 0.0, "fcf": 0.0, "total_debt": 0.0,
        "total_cash": 0.0, "div_yield": 1.3, "op_margin": 0.0, "roe": 0.0,
        "summary": "S&P 500 ETF", "filings": [],
        "history": pd.DataFrame({"Date": dates, "Close": [450.0 + i * 0.1 for i in range(len(dates))]}),
    }

    monkeypatch.setattr(run_daily.dt, "date", FakeDate)
    with patch("sys.argv", ["run_daily.py"]), \
         patch.object(run_daily, "run_pytorch_autoresearch_cycle", side_effect=fake_autoresearch), \
         patch.object(run_daily, "fetch_ticker_bundle", return_value=fake_bundle), \
         patch.object(run_daily, "fetch_benchmark_prices", return_value={"SPY": 500.0, "QQQ": 400.0, "DIA": 400.0}), \
         patch("src.autoresearch.call_llm", side_effect=RuntimeError("skip llm")), \
         patch("src.jed.call_llm", side_effect=RuntimeError("skip llm")), \
         patch("subprocess.run", return_value=MagicMock(returncode=0)):
        run_daily.main()

    log_entry = json.loads((tmp_path / "data" / "jed_log.jsonl").read_text(encoding="utf-8").strip())
    assert log_entry["date"] == "2026-12-25"
    assert len(log_entry["model_checkpoint_sha"]) == 12
    assert log_entry["model_target_weights"] == {"SPY": 1.0}
    assert log_entry["decision_source"] == "fallback_strategy_weights"



import json
from unittest.mock import patch

from src.jed import (
    GRADE_MIN_DAYS,
    INITIAL_INHERITANCE,
    MONTHLY_CONTRIBUTION,
    build_daily_squares,
    compute_jed_grade,
    compute_spy_streak,
    detect_lead_change,
    generate_jed_daily_line,
    monthly_deposit_between,
    update_jed_portfolio,
)


def _item(ticker: str, price: float, target_3y: float) -> dict:
    return {
        "bundle": {"ticker": ticker, "price": price},
        "analysis": {
            "long_term_thesis": f"{ticker} 3-year compounding thesis.",
            "valuation": "Attractive valuation.",
            "predictions": {"3y": {"price": target_3y}},
        },
    }


def test_monthly_contribution_deposits_2000_on_first_of_month():
    assert MONTHLY_CONTRIBUTION == 2000.00
    assert monthly_deposit_between("2026-12-23", "2026-12-24") == 0.0
    assert monthly_deposit_between("2026-12-31", "2027-01-01") == 2000.00
    assert monthly_deposit_between("2027-01-01", "2027-01-15") == 0.0
    assert monthly_deposit_between("2027-01-15", "2027-03-02") == 4000.00


def test_llm_has_full_cash_discretion_monthly_deposit_and_dynamic_etf_picks(tmp_path):
    items = [
        _item("NVDA", 100.0, 150.0),
        _item("GOOGL", 200.0, 260.0),
    ]
    bench = {"SPY": 500.0, "QQQ": 400.0, "DIA": 400.0}

    # Day 1 (Dec 23): $100k inheritance, LLM can buy SPY + NVDA (dynamic ETF/stock picks)
    llm_day1 = json.dumps({
        "research_note": "Reviewed NVDA and SPY; splitting Day-1 stake between NVDA and SPY.",
        "trades": [
            {"action": "BUY", "ticker": "NVDA", "amount": 50000.0, "reason": "Strong FCF growth."},
            {"action": "BUY", "ticker": "SPY", "amount": 50000.0, "reason": "Broad market anchor."},
        ],
    })
    with patch("src.jed.call_llm", return_value=llm_day1):
        day1 = update_jed_portfolio(tmp_path, "2026-12-23", items, bench, llm_cfg={"provider": "ollama"})

    assert day1["total_contributed"] == INITIAL_INHERITANCE
    assert len(day1["new_trades"]) == 2
    assert {h["ticker"] for h in day1["holdings"]} == {"NVDA", "SPY"}
    assert day1["cash"] < 1.0
    assert day1["grade"]["pending"] is True
    assert day1["grade"]["letter"] is None

    # Same-day rerun blocked even if last_trade_date is missing from jed_portfolio.json
    port_path = tmp_path / "jed_portfolio.json"
    raw_state = json.loads(port_path.read_text())
    raw_state.pop("last_trade_date", None)
    port_path.write_text(json.dumps(raw_state))

    rerun = update_jed_portfolio(tmp_path, "2026-12-23", items, bench, llm_cfg={"provider": "ollama"})
    assert rerun["new_trades"] == []

    # Jan 1: $2,000 monthly deposit lands in both Jed and SPY shadow index
    llm_jan1 = json.dumps({
        "research_note": "Jan 1 $2,000 deposit landed; holding cash for now.",
        "trades": [],
    })
    with patch("src.jed.call_llm", return_value=llm_jan1):
        jan1 = update_jed_portfolio(tmp_path, "2027-01-01", items, bench, llm_cfg={"provider": "ollama"})
    assert jan1["total_contributed"] == INITIAL_INHERITANCE + 2000.00
    assert jan1["cash"] == 2000.00


def test_every_research_run_writes_a_log_entry_even_when_no_trade(tmp_path):
    items = [
        _item("NVDA", 100.0, 150.0),
        _item("GOOGL", 200.0, 260.0),
    ]
    bench = {"SPY": 500.0, "QQQ": 400.0, "DIA": 400.0}
    winner = {"strategy_id": "conservative_margin_of_safety", "strategy_name": "Conservative Margin-of-Safety"}

    # Day 1: LLM chooses to hold 100% cash and do nothing
    llm_hold_day1 = json.dumps({
        "research_note": "Checked NVDA and GOOGL; waiting for better entry prices.",
        "trades": [],
    })
    with patch("src.jed.call_llm", return_value=llm_hold_day1):
        day1 = update_jed_portfolio(tmp_path, "2026-12-23", items, bench, llm_cfg={"provider": "ollama"}, winner=winner)

    assert day1["today_trades"] == []
    assert day1["today_summary"] == "Today: Jed did nothing."
    assert day1["cash"] == day1["total_contributed"]

    # Day 2: LLM buys $50k of NVDA and keeps the rest in cash by choice
    llm_partial_day2 = json.dumps({
        "research_note": "NVDA looks attractive; deploying $50k and keeping the rest in cash.",
        "trades": [{"action": "BUY", "ticker": "NVDA", "amount": 50000.0, "reason": "Strong 3Y upside."}],
    })
    with patch("src.jed.call_llm", return_value=llm_partial_day2):
        day2 = update_jed_portfolio(tmp_path, "2026-12-24", items, bench, llm_cfg={"provider": "ollama"}, winner=winner)

    assert len(day2["today_trades"]) == 1
    assert day2["cash"] == 50000.0

    # Verify jed_log.jsonl has BOTH days logged (quiet Day 1 + active Day 2)
    log_lines = [json.loads(l) for l in (tmp_path / "jed_log.jsonl").read_text().strip().splitlines()]
    assert len(log_lines) == 2
    assert log_lines[0]["date"] == "2026-12-23" and log_lines[0]["traded"] is False
    assert "waiting for better entry" in log_lines[0]["research_note"]
    assert log_lines[1]["date"] == "2026-12-24" and log_lines[1]["traded"] is True
    assert log_lines[1]["strategy_id"] == "conservative_margin_of_safety"


def test_streaks_lead_changes_and_day30_grade_unlock():
    history = [
        {"date": "2026-12-23", "jed_value": 100600.0, "benchmarks": {"SPY": {"value": 100200.0}}},
        {"date": "2026-12-24", "jed_value": 100800.0, "benchmarks": {"SPY": {"value": 100300.0}}},
        {"date": "2026-12-25", "jed_value": 99900.0, "benchmarks": {"SPY": {"value": 100400.0}}},
    ]
    squares = build_daily_squares(history)
    assert [s["emoji"] for s in squares] == ["🟩", "🟩", "🟥"]
    assert compute_spy_streak(squares[:2])["label"] == "2 days ahead of SPY"
    assert compute_spy_streak(squares)["label"] == "1 day behind SPY"
    assert detect_lead_change(squares[:2]) is False
    assert detect_lead_change(squares) is True

    bench = {"SPY": {"value": 100000.0, "return_pct": 0.0, "alpha_vs_jed_pct": 3.0}}
    g29 = compute_jed_grade(3.0, bench, [{"ticker": "NVDA"}], days_tracked=GRADE_MIN_DAYS - 1)
    assert g29["pending"] is True and g29["letter"] is None
    g30 = compute_jed_grade(3.0, bench, [{"ticker": "NVDA"}], days_tracked=GRADE_MIN_DAYS)
    assert g30["pending"] is False and g30["letter"] == "A"


def test_jed_voice_rejects_wall_street_jargon():
    jargon_resp = json.dumps({"line": "Generating +0.33% alpha with EV/EBITDA mean reversion."})
    with patch("src.jed.call_llm", return_value=jargon_resp):
        line = generate_jed_daily_line(
            today_trades=[{"action": "BUY", "ticker": "AMZN"}],
            day_number=2,
            spy_diff_dollars=327.0,
            streak_label="2 days ahead of SPY",
            cash=20000.0,
            as_of_date="2026-12-24",
            llm_cfg={"provider": "ollama"},
        )
    assert "alpha" not in line.lower()
    assert "ebitda" not in line.lower()
    assert "AMZN" in line


def test_model_audit_trail_logged_for_llm_veto_and_fallback(tmp_path):
    items = [_item("NVDA", 100.0, 140.0), _item("KTOS", 50.0, 75.0)]
    bench = {"SPY": 500.0, "QQQ": 400.0, "DIA": 400.0}
    winner = {"strategy_id": "train_py", "strategy_name": "StockAlphaNet", "score": 4.6521}
    weights = {"NVDA": 0.60, "KTOS": 0.25, "SPY": 0.15}

    # Day 1: LLM errors -> deterministic fallback buys strategy_weights and logs llm_error
    with patch("src.jed.call_llm", side_effect=TimeoutError("timed out")):
        d1 = update_jed_portfolio(
            tmp_path, "2026-12-24", items, bench,
            llm_cfg={"provider": "ollama"}, winner=winner,
            strategy_weights=weights, model_checkpoint_sha="abc123def456",
        )
    assert d1["decision_source"] == "fallback_strategy_weights"
    assert "TimeoutError" in d1["llm_error"]
    assert d1["model_checkpoint_sha"] == "abc123def456"
    assert d1["model_target_weights"] == weights
    assert d1["today_trades"][0]["model_checkpoint_sha"] == "abc123def456"
    assert d1["today_trades"][0]["decision_source"] == "fallback_strategy_weights"

    # Day 2: LLM exercises veto power and holds steady despite new target weights
    llm_hold = json.dumps({"research_note": "Passing on new model picks to avoid churn.", "trades": []})
    with patch("src.jed.call_llm", return_value=llm_hold):
        d2 = update_jed_portfolio(
            tmp_path, "2026-12-25", items, bench,
            llm_cfg={"provider": "ollama"}, winner=winner,
            strategy_weights={"KTOS": 0.85, "SPY": 0.15}, model_checkpoint_sha="999888777666",
        )
    assert d2["decision_source"] == "llm"
    assert d2.get("llm_error", "") == ""
    assert d2["model_checkpoint_sha"] == "999888777666"
    assert d2["model_target_weights"] == {"KTOS": 0.85, "SPY": 0.15}
    assert "NVDA" in d2["actual_weights"]

    log_rows = [json.loads(l) for l in (tmp_path / "jed_log.jsonl").read_text().strip().splitlines()]
    assert log_rows[0]["decision_source"] == "fallback_strategy_weights"
    assert log_rows[1]["decision_source"] == "llm"
    assert log_rows[1]["model_checkpoint_sha"] == "999888777666"
    assert log_rows[1]["model_target_weights"] == {"KTOS": 0.85, "SPY": 0.15}


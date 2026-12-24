import json
from unittest.mock import patch

from src.jed import (
    ANNUAL_WAGE_GROWTH,
    BASE_ANNUAL_SALARY,
    GRADE_MIN_DAYS,
    INITIAL_INHERITANCE,
    annual_salary_on,
    build_daily_squares,
    compute_jed_grade,
    compute_spy_streak,
    daily_budget_on,
    detect_lead_change,
    generate_jed_daily_line,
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


def test_plumber_salary_and_daily_budget_grow_with_inflation():
    s0 = annual_salary_on("2026-01-01", "2026-01-01")
    s1 = annual_salary_on("2026-01-01", "2027-01-01")
    assert s0 == BASE_ANNUAL_SALARY
    assert round(s1 / s0, 4) == round(1.0 + ANNUAL_WAGE_GROWTH, 4)
    assert daily_budget_on("2026-01-01", "2027-01-01") > daily_budget_on("2026-01-01", "2026-01-01")


def test_llm_has_full_cash_discretion_and_blocks_duplicate_same_day_batch(tmp_path):
    items = [
        _item("NVDA", 100.0, 150.0),
        _item("GOOGL", 200.0, 260.0),
        _item("AMZN", 270.0, 295.0),
    ]
    bench = {"SPY": 500.0, "QQQ": 400.0, "DIA": 400.0}

    # Day 1: LLM can freely deploy 100% of cash (no mandatory cash reserve)
    llm_all_in = json.dumps({
        "research_note": "Reviewed NVDA and GOOGL; putting full Day-1 stake into NVDA.",
        "trades": [{"action": "BUY", "ticker": "NVDA", "amount": 100178.08, "reason": "Highest tested 3Y upside."}],
    })
    with patch("src.jed.call_llm", return_value=llm_all_in):
        day1 = update_jed_portfolio(tmp_path, "2026-12-23", items, bench, llm_cfg={"provider": "ollama"})

    assert day1["total_contributed"] > INITIAL_INHERITANCE
    assert len(day1["new_trades"]) == 1
    assert day1["cash"] < 1.0  # Allowed to deploy down to ~$0 when LLM chooses
    assert day1["grade"]["pending"] is True
    assert day1["grade"]["letter"] is None

    # Same-day rerun blocked even if last_trade_date is missing from jed_portfolio.json
    port_path = tmp_path / "jed_portfolio.json"
    raw_state = json.loads(port_path.read_text())
    raw_state.pop("last_trade_date", None)
    port_path.write_text(json.dumps(raw_state))

    rerun = update_jed_portfolio(tmp_path, "2026-12-23", items, bench, llm_cfg={"provider": "ollama"})
    assert rerun["new_trades"] == []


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
    assert day2["cash"] > 50000.0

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

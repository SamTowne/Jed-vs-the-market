import json
from unittest.mock import patch

from src.publish import (
    load_bakeoff_adjustments,
    render_1y_svg_chart,
    render_all,
    render_bakeoff_svg,
)


def test_svg_charts_and_bakeoff_adjustments(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    exp = [
        {"timestamp": "2026-12-23T00:00:00Z", "strategy_id": "s1", "strategy_name": "Strat 1", "samples": 45, "eval_windows": 12, "walk_forward_mae_pct": 11.0, "range_hit_rate_pct": 44.4, "kept": False},
        {"timestamp": "2026-12-23T00:00:00Z", "strategy_id": "s2", "strategy_name": "Strat 2", "samples": 45, "eval_windows": 12, "walk_forward_mae_pct": 9.48, "range_hit_rate_pct": 55.6, "kept": True},
    ]
    (data_dir / "autoresearch_experiments.jsonl").write_text("\n".join(json.dumps(e) for e in exp) + "\n")

    bullets = load_bakeoff_adjustments(data_dir)
    assert len(bullets) == 2
    assert "WINNER (active)" in bullets[1]

    chart = render_1y_svg_chart({"JED": [("2026-01-01", 100000.0), ("2026-12-23", 112000.0)], "SPY": [("2026-01-01", 100000.0), ("2026-12-23", 108000.0)]})
    assert "<svg" in chart and "<polyline" in chart

    pipe = render_bakeoff_svg({"strategy_name": "Strat 2", "walk_forward_mae_pct": 9.48})
    assert "<svg" in pipe and "Strategy Bake-Off" in pipe
    assert "Reserve" not in pipe


def test_front_page_scoreboard_research_log_and_no_cash_reserve_rule(tmp_path):
    (tmp_path / "data").mkdir()
    winner = {"strategy_name": "Strat 2", "walk_forward_mae_pct": 9.48, "range_hit_rate_pct": 55.6}
    jed = {
        "start_date": "2026-12-23",
        "day_number": 2,
        "jed_value": 100615.0,
        "jed_return_pct": 0.44,
        "spy_value": 100288.0,
        "spy_diff_dollars": 327.0,
        "annual_salary": 65005.62,
        "daily_budget": 178.10,
        "cash": 0.0,
        "cash_pct": 0.0,
        "total_contributed": 100356.18,
        "benchmarks": {
            "SPY": {"value": 100288.0, "return_pct": 0.11, "alpha_vs_jed_pct": 0.33},
            "QQQ": {"value": 100240.0, "return_pct": 0.06, "alpha_vs_jed_pct": 0.38},
            "DIA": {"value": 100322.0, "return_pct": 0.14, "alpha_vs_jed_pct": 0.30},
        },
        "holdings": [{"ticker": "NVDA", "shares": 194.71, "avg_cost": 137.20, "price": 139.03, "value": 27071.45, "pnl": 357.30, "pnl_pct": 1.34}],
        "today_trades": [],
        "recent_trades": [{"date": "2026-12-23", "action": "BUY", "ticker": "NVDA", "shares": 194.71, "price": 137.20, "amount": 26714.15, "reason": "Good value."}],
        "today_summary": "Today: Jed did nothing.",
        "jed_line": "Nothing worth swinging a wrench at today—holding steady.",
        "research_note": "Checked all 5 tickers on 2026-12-24; staying fully invested.",
        "research_log": [
            {"date": "2026-12-23", "day_number": 1, "action_summary": "Today: bought NVDA.", "traded": True, "jed_line": "Cheap enough.", "research_note": "Bought NVDA."},
            {"date": "2026-12-24", "day_number": 2, "action_summary": "Today: Jed did nothing.", "traded": False, "jed_line": "Holding steady.", "research_note": "Checked all 5 tickers on 2026-12-24; staying fully invested."},
        ],
        "daily_squares": [
            {"date": "2026-12-23", "result": "W", "emoji": "🟩", "diff_dollars": 329.0},
            {"date": "2026-12-24", "result": "W", "emoji": "🟩", "diff_dollars": 327.0},
        ],
        "streak": {"direction": "ahead", "days": 2, "label": "2 days ahead of SPY"},
        "grade": {"letter": None, "pending": True, "days_tracked": 2, "unlock_day": 30, "note": "Unlocks on Day 30."},
        "chart_series": {
            "JED": [("2026-12-23", 100617.0), ("2026-12-24", 100615.0)],
            "SPY": [("2026-12-23", 100288.0), ("2026-12-24", 100288.0)],
        },
    }

    with patch("pathlib.Path.exists", return_value=False):
        digest_md, html_path, _ = render_all(tmp_path, "2026-12-24", "ollama:qwen3:8b", winner, [], {}, jed)

    readme_text = (tmp_path / "README.md").read_text()
    html_text = html_path.read_text()
    how_html = (tmp_path / "docs" / "how-it-works.html").read_text()
    how_md = (tmp_path / "HOW_IT_WORKS.md").read_text()
    recap_md = (tmp_path / "out" / "weekly_recap.md").read_text()

    # Scoreboard + research log + new repo URLs
    assert "JED vs. THE MARKET · Day 2" in readme_text
    assert "Jed $100,615" in readme_text and "SPY $100,288" in readme_text and "Jed +$327" in readme_text
    assert "2 days ahead of SPY" in readme_text
    assert "🟩🟩" in readme_text
    assert "Today: Jed did nothing." in readme_text
    assert "Checked all 5 tickers on 2026-12-24" in readme_text
    assert "Jed-vs-the-market" in readme_text
    assert "Jed's Research Log" in how_html and "Jed's Research Log" in how_md

    # No cash-reserve requirement anywhere, no old repo references, no front-page clutter
    for doc in [readme_text, html_text, how_html, how_md, recap_md]:
        assert "reserve" not in doc.lower()
        assert "dry powder" not in doc.lower()
        assert "jed-ai-stock-picks" not in doc.lower()
    assert "1-Year View" not in readme_text
    assert "$178.08" not in readme_text
    assert "QQQ" not in readme_text and "DIA" not in readme_text
    assert "Report Card" not in html_text
    assert "$2,000" in how_html and "$2,000" in how_md
    assert digest_md.exists()

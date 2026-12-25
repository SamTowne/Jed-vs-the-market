import json

from src.publish import (
    load_autoresearch_adjustments,
    render_1y_svg_chart,
    render_all,
    render_autoresearch_svg,
)


def test_svg_charts_and_autoresearch_adjustments(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    notes = [
        {"date": "2026-12-23", "experiment": 1, "kept": False, "strategy_name": "Strat 1", "challenger_score": 0.5, "research_note": "No improvement."},
        {"date": "2026-12-23", "experiment": 2, "kept": True, "strategy_name": "Strat 2", "challenger_score": 1.25, "research_note": "Improved OOS score."},
    ]
    (data_dir / "research_notes.jsonl").write_text("\n".join(json.dumps(n) for n in notes) + "\n")

    bullets = load_autoresearch_adjustments(data_dir)
    assert len(bullets) == 2
    assert "KEPT — Strat 2" in bullets[1]

    chart = render_1y_svg_chart({"JED": [("2026-01-01", 100000.0), ("2026-12-23", 112000.0)], "SPY": [("2026-01-01", 100000.0), ("2026-12-23", 108000.0)]})
    assert "<svg" in chart and "<polyline" in chart

    pipe = render_autoresearch_svg({"strategy_name": "Strat 2", "score": 1.25})
    assert "<svg" in pipe and "Karpathy Autoresearch" in pipe
    assert "prepare.py" in pipe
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

    digest_md, html_path = render_all(tmp_path, "2026-12-24", "ollama:qwen3:8b", winner, [], {}, jed)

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


def test_autoresearch_summary_and_model_audit_table(tmp_path):
    from src.publish import summarize_autoresearch

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    notes = [
        {"date": "2026-12-25", "experiment": 1, "kept": False, "strategy_name": "Alpha+Bad", "hypothesis": "Try bad LR.", "research_note": "DISCARDED", "incumbent_score": -1.5, "challenger_score": -2.0},
        {"date": "2026-12-25", "experiment": 2, "kept": True, "strategy_name": "Alpha+Rank", "hypothesis": "Boost rank weight to 0.35.", "research_note": "KEPT", "incumbent_score": 1.25, "challenger_score": 1.25},
        {"date": "2026-12-25", "experiment": 3, "kept": False, "strategy_name": "Alpha", "hypothesis": "No valid challenger generated.", "research_note": "Autoresearch error (TimeoutError: timed out); kept incumbent.", "incumbent_score": 1.25, "challenger_score": -999.0},
    ]
    (data_dir / "research_notes.jsonl").write_text("\n".join(json.dumps(n) for n in notes) + "\n")
    (data_dir / "results.tsv").write_text(
        "date\tcommit\tstatus\tscore\texcess_pct\tbeat_spy_pct\tloc\tstrategy_name\thypothesis\n"
        "2026-12-25\tabc1234\tdiscard\t-2.0\t-0.5\t45.0\t336\tAlpha+Bad\tTry bad LR.\n"
        "2026-12-25\tabc1234\tkeep\t1.25\t2.4\t62.5\t336\tAlpha+Rank\tBoost rank weight to 0.35.\n"
        "2026-12-25\tabc1234\tdiscard\t-999.0\t0.0\t0.0\t336\tAlpha\tNo valid challenger generated.\n"
    )
    (data_dir / "best_strategy.json").write_text(json.dumps({
        "strategy_name": "StockAlphaNet (~114k PyTorch ResNet)",
        "score": 1.25,
        "mean_excess_return_pct": 2.4,
        "beat_spy_rate_pct": 62.5,
        "num_params": 112230,
    }))

    ar = summarize_autoresearch(data_dir)
    assert ar["total"] == 3
    assert ar["kept"] == 1
    assert ar["discarded"] == 1
    assert ar["errors"] == 1
    assert ar["start_score"] == -1.5
    assert ar["end_score"] == 1.25
    assert ar["kept_runs"][0]["prev_score"] == -1.5
    assert ar["kept_runs"][0]["new_score"] == 1.25
    assert ar["kept_runs"][0]["excess_pct"] == 2.4
    assert ar["kept_runs"][0]["beat_spy_pct"] == 62.5

    winner = {"strategy_name": "StockAlphaNet (~114k PyTorch ResNet)", "score": 1.25, "num_params": 112230, "checkpoint_sha": "deadbeef1234"}
    jed = {
        "start_date": "2026-12-24",
        "day_number": 2,
        "jed_value": 100000.0,
        "jed_return_pct": 0.0,
        "cash": 20000.0,
        "cash_pct": 20.0,
        "total_contributed": 100000.0,
        "benchmarks": {"SPY": {"value": 100000.0, "return_pct": 0.0}},
        "holdings": [{"ticker": "NVDA", "shares": 800.0, "avg_cost": 100.0, "price": 100.0, "value": 80000.0, "pnl": 0.0, "pnl_pct": 0.0}],
        "model_checkpoint_sha": "deadbeef1234",
        "model_val_score": 1.25,
        "model_target_weights": {"NVDA": 0.80, "KTOS": 0.20},
        "actual_weights": {"NVDA": 0.80, "CASH": 0.20},
        "decision_source": "llm",
    }
    render_all(tmp_path, "2026-12-25", "ollama:qwen3:8b", winner, [], {}, jed)
    how_md = (tmp_path / "HOW_IT_WORKS.md").read_text()
    how_html = (tmp_path / "docs" / "how-it-works.html").read_text()

    for doc in (how_md, how_html):
        assert "Experiments That Updated Incumbent Weights" in doc
        assert "Alpha+Rank" in doc
        assert "deadbeef1234" in doc
        assert "Qwen LLM (veto-enabled)" in doc
        assert "KTOS" in doc and "Vetoed / not bought" in doc
        assert "Aligned with model" in doc
        assert "eval_harness" not in doc
        assert "Owned by train.py" not in doc


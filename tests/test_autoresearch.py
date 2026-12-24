import json
from unittest.mock import patch

import pandas as pd

from src.autoresearch import (
    STRATEGIES,
    _price_at_or_before,
    compute_quant_baselines,
    generate_tear_sheet_and_predictions,
    run_strategy_bakeoff,
    validate_reasoning_text,
)


def _sample_bundle(ticker="CCI"):
    dates = pd.date_range(end=pd.Timestamp("2026-12-23"), periods=600, freq="D")
    closes = [80.0 + i * 0.03 for i in range(len(dates))]
    return {
        "ticker": ticker,
        "name": f"{ticker} Corp",
        "sector": "Real Estate",
        "industry": "REIT",
        "price": closes[-1],
        "low_52w": 75.0,
        "high_52w": 100.0,
        "market_cap": 38e9,
        "ev_ebitda": 20.0,
        "fwd_pe": 25.0,
        "fcf": 1e9,
        "total_debt": 20e9,
        "total_cash": 200e6,
        "div_yield": 4.5,
        "op_margin": 0.45,
        "roe": 0.15,
        "summary": "Tower operator.",
        "filings": [{"form": "10-Q", "date": "2026-11-04", "url": "https://sec.gov/x"}],
        "history": pd.DataFrame({"Date": dates, "Close": closes}),
    }


def test_price_at_or_before():
    b = _sample_bundle()
    p = _price_at_or_before(b["history"], pd.Timestamp("2026-12-23"))
    assert p is not None and p > 80.0
    assert _price_at_or_before(b["history"], pd.Timestamp("1990-01-01")) is None


def test_strategy_bakeoff_uses_rolling_windows_not_just_today(tmp_path):
    winner = run_strategy_bakeoff([_sample_bundle()], tmp_path)
    assert winner["kept"] is True
    assert winner["mode"] == "strategy_bakeoff"
    assert winner["evaluation_method"] == "rolling_walk_forward"
    # Rolling origins across 600 days produce many distinct evaluation endpoints (not 1 endpoint = today)
    assert winner["eval_windows"] > 3
    assert winner["samples"] > 3
    assert (tmp_path / "best_strategy.json").exists()
    exp_lines = (tmp_path / "autoresearch_experiments.jsonl").read_text().strip().splitlines()
    assert len(exp_lines) == len(STRATEGIES)


def test_validate_reasoning_rejects_stale_dates_and_contradictions():
    # Stale Q4 2023 citation on 2026-12-23
    stale = validate_reasoning_text(
        "AI demand spikes in Q4 2023 drive near-term pricing power.",
        as_of_date="2026-12-23",
    )
    assert any("stale_year:2023" in i for i in stale)

    # Contradictory 30-40% discount alongside 8.5% actual upside
    contradict = validate_reasoning_text(
        "AMZN offers a 30-40% discount to cash flow with a 13% upside to its 3Y target.",
        as_of_date="2026-12-23",
        computed_upsides_pct={"3m": 0.1, "6m": 0.2, "12m": 0.5, "3y": 8.5},
    )
    assert any("discount_contradiction" in i for i in contradict)

    # Clean, consistent note passes
    ok = validate_reasoning_text(
        "As of 2026-12-23, CCI trades near fair value with roughly 9% upside over 3 years.",
        as_of_date="2026-12-23",
        computed_upsides_pct={"3m": 1.0, "6m": 2.0, "12m": 4.0, "3y": 9.0},
    )
    assert ok == []


def test_generate_tear_sheet_uses_tested_quant_targets_and_rejects_bad_llm_output(tmp_path):
    bundle = _sample_bundle()
    winner = run_strategy_bakeoff([bundle], tmp_path)
    horizons = {"3m": 90, "6m": 180, "12m": 365, "3y": 1095}
    quant = compute_quant_baselines(bundle, winner, horizons)

    valid_json = json.dumps({
        "moat": "Strong tower network moat.",
        "valuation": "Trades near fair value relative to cash flows.",
        "balance_sheet": "Manageable debt backed by recurring leases.",
        "long_term_thesis": "Steady 3-year cash flow compounding with rate sensitivity as main risk.",
        "predictions": {
            "3m": {"price": 99.0, "low": 90.0, "high": 108.0, "rationale": "Steady leasing in 2026."},
            "6m": {"price": 101.0, "low": 90.0, "high": 112.0, "rationale": "Gradual growth."},
            "12m": {"price": 104.0, "low": 92.0, "high": 116.0, "rationale": "Cash flow compounding."},
            "3y": {"price": 120.0, "low": 100.0, "high": 140.0, "rationale": "Long-term compounding."},
        },
    })
    with patch("src.autoresearch.call_llm", return_value=valid_json):
        res = generate_tear_sheet_and_predictions(bundle, winner, horizons, {"provider": "ollama"}, as_of_date="2026-12-23")

    assert res["moat"] == "Strong tower network moat."
    # Official trading target is the backtested quant target, NOT the untested LLM 120.0
    assert res["predictions"]["3y"]["price"] == quant["3y"]["mid"]
    # Optional LLM target is logged separately for future accuracy comparison
    assert res["predictions"]["3y"]["llm_price"] == 120.0

    # Contradictory/stale LLM output gets rejected and falls back to clean dated text
    bad_json = json.dumps({
        "moat": "Great moat.",
        "valuation": "Offers a 40% discount to cash flow.",
        "balance_sheet": "Fine.",
        "long_term_thesis": "Booming demand since Q4 2023.",
        "predictions": {
            "3m": {"price": 99.0, "low": 90.0, "high": 108.0, "rationale": "Q4 2023 surge."},
            "6m": {"price": 101.0, "low": 90.0, "high": 112.0, "rationale": "Fine."},
            "12m": {"price": 104.0, "low": 92.0, "high": 116.0, "rationale": "Fine."},
            "3y": {"price": 120.0, "low": 100.0, "high": 140.0, "rationale": "Fine."},
        },
    })
    with patch("src.autoresearch.call_llm", return_value=bad_json):
        cleaned = generate_tear_sheet_and_predictions(bundle, winner, horizons, {"provider": "ollama"}, as_of_date="2026-12-23")
    assert "2023" not in cleaned["long_term_thesis"]
    assert "2023" not in cleaned["predictions"]["3m"]["rationale"]
    assert "40% discount" not in cleaned["valuation"]

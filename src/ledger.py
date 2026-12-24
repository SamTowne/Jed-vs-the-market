"""Append-only prediction ledger (JSONL) and Two-Tier Accuracy Matrix evaluator."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path


def append_predictions(
    data_dir: Path,
    run_date: str,
    ticker: str,
    current_price: float,
    predictions: dict,
    horizons_days: dict[str, int],
    model_label: str,
    strategy_id: str,
) -> None:
    """Append today's predictions for a ticker to data/predictions.jsonl (idempotent per date+ticker+horizon)."""
    ledger_path = data_dir / "predictions.jsonl"
    existing_keys = set()
    if ledger_path.exists():
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            existing_keys.add((row["prediction_date"], row["ticker"], row["horizon"]))

    base_dt = dt.date.fromisoformat(run_date)
    new_rows = []
    for horizon, days in horizons_days.items():
        if (run_date, ticker, horizon) in existing_keys:
            continue
        p = predictions[horizon]
        target_date = (base_dt + dt.timedelta(days=days)).isoformat()
        row = {
            "prediction_date": run_date,
            "target_date": target_date,
            "ticker": ticker,
            "horizon": horizon,
            "entry_price": round(current_price, 2),
            "predicted_price": round(float(p["price"]), 2),
            "range_low": round(float(p["low"]), 2),
            "range_high": round(float(p["high"]), 2),
            "rationale": p.get("rationale", ""),
            "model": model_label,
            "strategy_id": strategy_id,
        }
        if p.get("llm_price") is not None:
            row["llm_price"] = round(float(p["llm_price"]), 2)
        new_rows.append(row)

    if new_rows:
        data_dir.mkdir(parents=True, exist_ok=True)
        with ledger_path.open("a", encoding="utf-8") as f:
            for row in new_rows:
                f.write(json.dumps(row) + "\n")


def evaluate_accuracy_matrix(data_dir: Path, current_prices: dict[str, float], as_of_date: str) -> dict:
    """Compute Tier 1 (Matured Scorecard) and Tier 2 (Live In-Flight Drift Tracker)."""
    ledger_path = data_dir / "predictions.jsonl"
    if not ledger_path.exists():
        return {"as_of": as_of_date, "matured": [], "in_flight": [], "summary": {}}

    matured = []
    in_flight = []
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        ticker = row["ticker"]
        actual = current_prices.get(ticker)
        if actual is None:
            continue
        pred = float(row["predicted_price"])
        err_pct = (actual - pred) / pred * 100.0
        abs_err_pct = abs(err_pct)
        in_range = float(row["range_low"]) <= actual <= float(row["range_high"])

        enriched = {
            **row,
            "actual_price": round(actual, 2),
            "error_pct": round(err_pct, 2),
            "abs_error_pct": round(abs_err_pct, 2),
            "in_range": in_range,
        }
        if as_of_date >= row["target_date"]:
            enriched["status"] = "MATURED"
            matured.append(enriched)
        else:
            days_left = (dt.date.fromisoformat(row["target_date"]) - dt.date.fromisoformat(as_of_date)).days
            enriched["status"] = "IN_FLIGHT"
            enriched["days_remaining"] = days_left
            in_flight.append(enriched)

    summary = {
        "total_predictions": len(matured) + len(in_flight),
        "matured_count": len(matured),
        "in_flight_count": len(in_flight),
        "matured_mae_pct": round(sum(r["abs_error_pct"] for r in matured) / len(matured), 2) if matured else None,
        "matured_range_hit_pct": round(sum(1 for r in matured if r["in_range"]) / len(matured) * 100.0, 1) if matured else None,
    }
    matrix = {"as_of": as_of_date, "summary": summary, "matured": matured, "in_flight": in_flight}
    (data_dir / "accuracy_matrix.json").write_text(json.dumps(matrix, indent=2), encoding="utf-8")
    return matrix

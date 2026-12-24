import json

from src.ledger import append_predictions, evaluate_accuracy_matrix


def test_append_predictions_is_idempotent(tmp_path):
    preds = {
        "3m": {"price": 95.0, "low": 90.0, "high": 100.0, "rationale": "test"},
        "6m": {"price": 98.0, "low": 90.0, "high": 106.0, "rationale": "test"},
    }
    horizons = {"3m": 90, "6m": 180}
    append_predictions(tmp_path, "2026-01-01", "CCI", 90.0, preds, horizons, "ollama:qwen3:8b", "strat_1")
    append_predictions(tmp_path, "2026-01-01", "CCI", 90.0, preds, horizons, "ollama:qwen3:8b", "strat_1")

    lines = (tmp_path / "predictions.jsonl").read_text().strip().splitlines()
    assert len(lines) == 2


def test_evaluate_accuracy_matrix_matured_and_inflight(tmp_path):
    rows = [
        {
            "prediction_date": "2026-01-01",
            "target_date": "2026-04-01",
            "ticker": "CCI",
            "horizon": "3m",
            "entry_price": 90.0,
            "predicted_price": 100.0,
            "range_low": 95.0,
            "range_high": 105.0,
            "rationale": "matured test",
            "model": "ollama:qwen3:8b",
            "strategy_id": "s1",
        },
        {
            "prediction_date": "2026-01-01",
            "target_date": "2027-01-01",
            "ticker": "CCI",
            "horizon": "12m",
            "entry_price": 90.0,
            "predicted_price": 110.0,
            "range_low": 100.0,
            "range_high": 120.0,
            "rationale": "in-flight test",
            "model": "ollama:qwen3:8b",
            "strategy_id": "s1",
        },
    ]
    (tmp_path / "predictions.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    matrix = evaluate_accuracy_matrix(tmp_path, {"CCI": 102.0}, "2026-06-01")
    assert matrix["summary"]["matured_count"] == 1
    assert matrix["summary"]["in_flight_count"] == 1
    assert matrix["summary"]["matured_mae_pct"] == 2.0
    assert matrix["summary"]["matured_range_hit_pct"] == 100.0
    assert matrix["matured"][0]["in_range"] is True
    assert matrix["in_flight"][0]["days_remaining"] > 0

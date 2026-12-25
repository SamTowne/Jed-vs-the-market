import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd

def _make_history(start: str, periods: int, start_price: float, daily_ret: float) -> pd.DataFrame:
    dates = pd.date_range(start=start, periods=periods, freq="B")
    prices = [start_price * ((1.0 + daily_ret) ** i) for i in range(periods)]
    return pd.DataFrame({"Date": dates, "Close": prices})


def test_pytorch_autoresearch_cycle_promotes_model_pt(tmp_path):
    import prepare
    from src.autoresearch_loop import run_pytorch_autoresearch_cycle

    spy = _make_history("2023-01-01", 320, 400.0, 0.0003)
    win = _make_history("2023-01-01", 320, 100.0, 0.0014)
    lose = _make_history("2023-01-01", 320, 100.0, -0.0006)
    ds = prepare.build_dataset_from_frames({"SPY": spy, "WIN": win, "LOSE": lose})

    strat_path = tmp_path / "train.py"
    strat_path.write_text('''"""Dummy PyTorch train.py."""
from dataclasses import dataclass
import torch

STRATEGY_NAME = "DummyNet"

@dataclass
class ModelConfig:
    lr: float = 0.01

def train_and_eval(dataset=None, time_budget=1.0, save_path=None):
    w = torch.nn.Linear(16, 1)
    if save_path is not None:
        torch.save({"state_dict": w.state_dict()}, save_path)
    return {"val_score": 1.0, "val_excess_pct": 1.0, "beat_spy_rate": 60.0, "max_drawdown_pct": 2.0, "samples": 5, "num_params": 17, "num_steps": 5, "strategy_name": STRATEGY_NAME}
''', encoding="utf-8")

    better_code = strat_path.read_text(encoding="utf-8").replace('"val_score": 1.0', '"val_score": 2.5').replace("DummyNet", "BetterNet")
    llm_resp = json.dumps({
        "hypothesis": "Improve PyTorch architecture.",
        "strategy_name": "BetterNet",
        "code": better_code,
        "research_note": "BetterNet reached val_score 2.5.",
    })

    data_dir = tmp_path / "data"
    with patch("src.autoresearch_loop.call_llm", return_value=llm_resp):
        res = run_pytorch_autoresearch_cycle(
            strategy_path=strat_path,
            data_dir=data_dir,
            dataset=ds,
            llm_cfg={"provider": "ollama"},
            run_date="2026-12-24",
            time_budget=0.5,
            max_experiments=1,
        )

    assert res["kept"] is True
    assert res["baseline_score"] == 1.0
    assert (data_dir / "model.pt").exists()
    assert "BetterNet" in strat_path.read_text(encoding="utf-8")

    notes = [json.loads(l) for l in (data_dir / "research_notes.jsonl").read_text().strip().splitlines()]
    assert len(notes) == 1
    assert notes[0]["prev_incumbent_score"] == 1.0
    assert notes[0]["incumbent_score"] == 2.5
    assert "score improved" in notes[0]["research_note"]
    assert notes[0]["excess_pct"] == 1.0
    assert notes[0]["beat_spy_pct"] == 60.0


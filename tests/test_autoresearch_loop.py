import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.autoresearch_loop import run_autoresearch_cycle


def _make_history(start: str, periods: int, start_price: float, daily_ret: float) -> pd.DataFrame:
    dates = pd.date_range(start=start, periods=periods, freq="B")
    prices = [start_price * ((1.0 + daily_ret) ** i) for i in range(periods)]
    return pd.DataFrame({"Date": dates, "Close": prices})


def _write_baseline_strategy(path: Path) -> str:
    code = '''"""Baseline strategy."""
STRATEGY_NAME = "Baseline 50-50 Cash"
STRATEGY_HYPOTHESIS = "Hold 50% SPY, 50% cash."

def target_weights(history_by_ticker, fundamentals_by_ticker, as_of_date):
    return {"SPY": 0.5}
'''
    path.write_text(code, encoding="utf-8")
    return code


def test_autoresearch_keeps_winning_challenger_and_logs_notes(tmp_path):
    strat_path = tmp_path / "active_strategy.py"
    _write_baseline_strategy(strat_path)
    data_dir = tmp_path / "data"

    spy_hist = _make_history("2025-01-01", 320, 400.0, 0.0003)
    win_hist = _make_history("2025-01-01", 320, 100.0, 0.0014)
    bundles = [
        {"ticker": "WIN", "history": win_hist, "fundamentals": {}},
        {"ticker": "SPY", "history": spy_hist, "fundamentals": {}},
    ]

    better_code = '''"""Challenger strategy."""
STRATEGY_NAME = "Momentum Leader WIN"
STRATEGY_HYPOTHESIS = "Rotate 100% into top momentum stock WIN."

def target_weights(history_by_ticker, fundamentals_by_ticker, as_of_date):
    return {"WIN": 1.0} if "WIN" in history_by_ticker else {"SPY": 1.0}
'''
    llm_resp = json.dumps({
        "hypothesis": "Rotating into strong momentum leader WIN beats 50% SPY / 50% cash.",
        "strategy_name": "Momentum Leader WIN",
        "code": better_code,
        "research_note": "Tested 100% WIN vs 50% SPY; WIN beat SPY across all out-of-sample windows.",
    })

    with patch("src.autoresearch_loop.call_llm", return_value=llm_resp):
        res = run_autoresearch_cycle(
            strategy_path=strat_path,
            data_dir=data_dir,
            bundles=bundles,
            spy_history=spy_hist,
            llm_cfg={"provider": "ollama"},
            run_date="2026-12-24",
            horizon_days=60,
            step_days=30,
            min_prior_days=120,
            min_samples=2,
            max_experiments=1,
        )

    assert res["kept"] is True
    assert res["status"] == "keep"
    assert "Momentum Leader WIN" in strat_path.read_text(encoding="utf-8")
    assert (data_dir / "results.tsv").exists()
    assert "keep" in (data_dir / "results.tsv").read_text(encoding="utf-8")
    notes = [json.loads(l) for l in (data_dir / "research_notes.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(notes) == 1
    assert notes[0]["kept"] is True


def test_autoresearch_discards_losing_or_unsafe_challenger_and_reverts(tmp_path):
    strat_path = tmp_path / "active_strategy.py"
    baseline_code = _write_baseline_strategy(strat_path)
    data_dir = tmp_path / "data"

    spy_hist = _make_history("2025-01-01", 320, 400.0, 0.0005)
    bundles = [{"ticker": "SPY", "history": spy_hist, "fundamentals": {}}]

    unsafe_code = '''import os
STRATEGY_NAME = "Unsafe"
STRATEGY_HYPOTHESIS = "Bad"
def target_weights(h, f, d):
    return {"SPY": 1.0}
'''
    llm_resp = json.dumps({
        "hypothesis": "Try importing os.",
        "strategy_name": "Unsafe",
        "code": unsafe_code,
        "research_note": "Attempted unsafe import.",
    })

    with patch("src.autoresearch_loop.call_llm", return_value=llm_resp):
        res = run_autoresearch_cycle(
            strategy_path=strat_path,
            data_dir=data_dir,
            bundles=bundles,
            spy_history=spy_hist,
            llm_cfg={"provider": "ollama"},
            run_date="2026-12-24",
            horizon_days=60,
            step_days=30,
            min_prior_days=120,
            min_samples=2,
        )

    assert res["kept"] is False
    assert res["status"] == "discard"
    assert strat_path.read_text(encoding="utf-8") == baseline_code
    assert "discard" in (data_dir / "results.tsv").read_text(encoding="utf-8")


def test_autoresearch_multi_experiment_config_and_search_replace_patches(tmp_path):
    strat_path = tmp_path / "active_strategy.py"
    strat_path.write_text('''"""Baseline with StrategyConfig."""
from dataclasses import dataclass

STRATEGY_NAME = "Baseline Config"
STRATEGY_HYPOTHESIS = "50% SPY"

@dataclass
class StrategyConfig:
    spy_weight: float = 0.50

DEFAULT_CONFIG = StrategyConfig()

def target_weights(history_by_ticker, fundamentals_by_ticker, as_of_date):
    return {"SPY": DEFAULT_CONFIG.spy_weight}
''', encoding="utf-8")
    data_dir = tmp_path / "data"

    spy_hist = _make_history("2025-01-01", 320, 400.0, 0.0004)
    win_hist = _make_history("2025-01-01", 320, 100.0, 0.0014)
    bundles = [
        {"ticker": "WIN", "history": win_hist, "fundamentals": {}},
        {"ticker": "SPY", "history": spy_hist, "fundamentals": {}},
    ]

    # Exp 1: config_patch increases spy_weight to 0.90 (beats 0.50)
    exp1 = json.dumps({
        "hypothesis": "Increase SPY weight from 0.50 to 0.90.",
        "strategy_name": "SPY 90%",
        "config_patch": {"spy_weight": 0.90},
        "research_note": "Raising SPY weight to 0.90 improved out-of-sample return.",
    })
    # Exp 2: search_replace switches target_weights to 100% WIN (beats SPY 90%)
    exp2 = json.dumps({
        "hypothesis": "Rotate into momentum leader WIN.",
        "strategy_name": "WIN 100%",
        "search_replace": {
            "old": '    return {"SPY": DEFAULT_CONFIG.spy_weight}',
            "new": '    return {"WIN": 1.0} if "WIN" in history_by_ticker else {"SPY": 1.0}',
        },
        "research_note": "Rotating into WIN beat SPY 90%.",
    })

    with patch("src.autoresearch_loop.call_llm", side_effect=[exp1, exp2]):
        res = run_autoresearch_cycle(
            strategy_path=strat_path,
            data_dir=data_dir,
            bundles=bundles,
            spy_history=spy_hist,
            llm_cfg={"provider": "ollama"},
            run_date="2026-12-24",
            horizon_days=60,
            step_days=30,
            min_prior_days=120,
            min_samples=2,
            max_experiments=2,
        )

    assert res["kept"] is True
    assert res["experiments_run"] == 2
    assert res["kept_count"] == 2
    final_code = strat_path.read_text(encoding="utf-8")
    assert "0.9" in final_code
    assert '"WIN": 1.0' in final_code
    notes = [json.loads(l) for l in (data_dir / "research_notes.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(notes) == 2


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
    assert (data_dir / "model.pt").exists()
    assert "BetterNet" in strat_path.read_text(encoding="utf-8")

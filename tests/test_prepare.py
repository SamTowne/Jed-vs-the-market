import pandas as pd
import torch

import prepare


def _make_price_df(start: str, periods: int, start_price: float, daily_ret: float) -> pd.DataFrame:
    dates = pd.date_range(start=start, periods=periods, freq="B")
    prices = [start_price * ((1.0 + daily_ret) ** i) for i in range(periods)]
    return pd.DataFrame({"Date": dates, "Close": prices})


def test_build_dataset_causal_split_and_no_leakage():
    spy = _make_price_df("2023-01-01", 400, 400.0, 0.0003)
    win = _make_price_df("2023-01-01", 400, 100.0, 0.0012)
    lose = _make_price_df("2023-01-01", 400, 100.0, -0.0006)

    ds = prepare.build_dataset_from_frames({"SPY": spy, "WIN": win, "LOSE": lose})
    assert ds["train_x"].ndim == 2
    assert ds["train_x"].shape[1] == prepare.NUM_FEATURES
    assert ds["val_x"].shape[1] == prepare.NUM_FEATURES
    assert torch.isfinite(ds["train_x"]).all()
    assert torch.isfinite(ds["train_y"]).all()
    assert torch.isfinite(ds["val_x"]).all()
    assert torch.isfinite(ds["val_y"]).all()
    assert ds["max_train_date"] < ds["min_val_date"]
    assert ds["latest_x"].shape[1] == prepare.NUM_FEATURES
    assert set(ds["latest_tickers"]) >= {"WIN", "LOSE", "SPY"}


def test_make_dataloader_and_evaluate_score():
    spy = _make_price_df("2023-01-01", 400, 400.0, 0.0003)
    win = _make_price_df("2023-01-01", 400, 100.0, 0.0015)
    lose = _make_price_df("2023-01-01", 400, 100.0, -0.0008)
    ds = prepare.build_dataset_from_frames({"SPY": spy, "WIN": win, "LOSE": lose})

    loader = prepare.make_dataloader(ds, split="train", batch_size=32, device="cpu")
    bx, by, epoch = next(loader)
    assert bx.shape[1] == prepare.NUM_FEATURES
    assert by.shape[0] == bx.shape[0]
    assert epoch >= 0

    dummy_model = torch.nn.Linear(prepare.NUM_FEATURES, 1)
    metrics = prepare.evaluate_score(dummy_model, ds, device="cpu", top_k=2)
    for k in ("val_score", "val_excess_pct", "beat_spy_rate", "max_drawdown_pct", "samples"):
        assert k in metrics
    assert metrics["samples"] > 0

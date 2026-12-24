import pandas as pd
import torch

import prepare
import train


def _make_price_df(start: str, periods: int, start_price: float, daily_ret: float) -> pd.DataFrame:
    dates = pd.date_range(start=start, periods=periods, freq="B")
    prices = [start_price * ((1.0 + daily_ret) ** i) for i in range(periods)]
    return pd.DataFrame({"Date": dates, "Close": prices})


def test_stock_alpha_net_param_count_and_training_step():
    cfg = train.ModelConfig()
    model = train.StockAlphaNet(cfg)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert 50_000 <= n_params <= 200_000

    x = torch.randn(32, prepare.NUM_FEATURES)
    y = torch.randn(32) * 0.05
    opt = train.setup_optimizer(model, cfg)
    loss0 = train.compute_loss(model(x).squeeze(-1), y)
    loss0.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    assert torch.isfinite(loss0)


def test_train_and_eval_and_predict_weights(tmp_path):
    spy = _make_price_df("2023-01-01", 320, 400.0, 0.0003)
    win = _make_price_df("2023-01-01", 320, 100.0, 0.0014)
    lose = _make_price_df("2023-01-01", 320, 100.0, -0.0007)
    ds = prepare.build_dataset_from_frames({"SPY": spy, "WIN": win, "LOSE": lose})

    ckpt_path = tmp_path / "model.pt"
    result = train.train_and_eval(dataset=ds, time_budget=1.5, save_path=ckpt_path, device="cpu")
    assert ckpt_path.exists()
    assert "val_score" in result
    assert result["num_steps"] >= 1

    weights = train.predict_weights_from_checkpoint(ckpt_path, ds["latest_x"], ds["latest_tickers"], device="cpu")
    assert isinstance(weights, dict)
    assert all(0.0 <= w <= 1.0 for w in weights.values())
    assert sum(weights.values()) <= 1.0 + 1e-6

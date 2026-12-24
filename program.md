# Jed Autoresearch Program (`program.md`)

You are Jed's autonomous quantitative researcher (aligned with `karpathy/autoresearch`). Your goal is simple: **maximize `val_score`** (out-of-sample excess return vs. `SPY` on the Russell 1000 validation split).

## Setup & Files
- `prepare.py` — **Read-only.** Fixed Russell 1000 data cache, 16 causal features, `make_dataloader`, `TIME_BUDGET`, and `evaluate_score`. Never modify.
- `train.py` — **The only file you modify.** Shared ~114k-parameter PyTorch `StockAlphaNet`, loss function, optimizer, LR schedule, and time-budgeted training loop.
- `uv run train.py > run.log 2>&1` — Runs one training experiment and prints `val_score:`, `val_excess_pct:`, `beat_spy_rate:`, `max_drawdown_pct:`, `num_params_K:`.

## Rules
1. **One Hypothesis Per Experiment:** Read `train.py` and recent `data/results.tsv` / `data/research_notes.jsonl`. Propose ONE concrete architectural, loss, optimizer, hyperparameter, or portfolio-mapping change.
2. **Simplicity Criterion:** Equal or better `val_score` with fewer lines of code is a win. Adding >20 LOC requires a meaningful `val_score` gain (`>= +0.05`).
3. **Keep or Discard:** Keep `train.py` + `data/model.pt` only if `val_score` beats the incumbent. Otherwise discard and revert `train.py`.
4. **Log Everything:** Every experiment appends to `data/results.tsv` and `data/research_notes.jsonl` so future runs and Jed's daily trade decisions build on cumulative evidence.

# How Jed vs. The Market Works

[← Back to Scoreboard](README.md) · [Live Dashboard](https://samtowne.github.io/Jed-vs-the-market/) · **Model:** `ollama:qwen3:8b` · **Updated:** `2026-12-23`

## 1. The Rules (Plumber Cashflow & Guardrails)
- **Starting Stake:** $100,000 inheritance on Day 1.
- **Monthly Contribution:** $2,000.00/month deposited on the 1st of each month into Jed and each shadow index.
- **Total Contributed Since 2026-12-23:** $100,000.00.
- **Cash:** No mandatory cash floor—the AI can stay fully invested or hold cash whenever it chooses. Current cash: **$100,000.00 (100.0%)**.
- **1 Batch Per Day Cap:** At most one batch of trades per calendar day. Most days, doing nothing is fine—every research run still writes an entry to `data/jed_log.jsonl`.
- **Report Card:** Unlocks on Day 30 (currently Day 0).

## 2. The Pipeline (Karpathy Autoresearch)
`$100k + $2,000/month` → `Dated Fundamentals & SEC Filings` → `Karpathy Autoresearch Loop (Multi-Factor Value, Momentum & SPY-Regime v1)` → `Decide (Any Stock/ETF/SPY or Hold Cash) & Log Every Run` → `Score vs. SPY`

Each run follows Karpathy's `autoresearch` loop (`program.md` + `strategies/active_strategy.py` + locked `src/eval_harness.py`): the agent proposes a hypothesis, edits the sandboxed strategy module, evaluates it strictly out-of-sample against `SPY` with zero lookahead, keeps improvements (reverting losers), and logs research notes to `data/research_notes.jsonl` and `data/results.tsv`. Jed can pick any stock or ETF (including `SPY`) or hold cash, speaking in plumber talk on the front page.

### Latest Autoresearch & Bake-Off Results
- No strategy bake-off runs logged yet.

## 3. Jed's Research Log (Every Run, Trade or Hold)
- `2026-12-23` (Day 0) **Ready for Day 1.** *"Uncle's check just cleared. Toolbox is packed and waiting for the opening bell."* — Fresh start initialized. Waiting for first live run_daily.py execution.

## 4. Full Benchmark Comparison (SPY, QQQ, DIA)
| Account / Benchmark | Value | Return | vs. Jed ($) |
|---|---:|---:|---:|
| **Jed's Portfolio** | **$100,000.00** | **+0.00%** | — |
| SPY (Same Deposits) | $100,000.00 | +0.00% | +$0.00 |
| QQQ (Same Deposits) | $100,000.00 | +0.00% | +$0.00 |
| DIA (Same Deposits) | $100,000.00 | +0.00% | +$0.00 |

## 5. Detailed Holdings Ledger (Exact Shares & Cost Basis)
| Holding | Shares | Avg Cost | Current | Value | P&L |
|---|---:|---:|---:|---:|---:|
| **CASH (USD)** | — | $1.00 | $1.00 | $100,000.00 (100.0%) | — |
| **TOTAL PORTFOLIO** | — | — | — | **$100,000.00** | **+0.00%** |

## 6. Recent Trade History (Last 15 Trades)
- No trades logged yet.

## 7. Prediction Ledger Status
- **Matured predictions:** 0 · **In-flight predictions:** 0
- Raw receipts: `data/jed_portfolio.json` · `data/jed_log.jsonl` · `data/jed_trades.jsonl` · `data/predictions.jsonl` · `data/accuracy_matrix.json`

> [!WARNING]
> **NOT FINANCIAL ADVICE: Jed is a simulation and an open-source experiment. Do not bet your plumbing money based on a local LLM.**

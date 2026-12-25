# How Jed vs. The Market Works

[← Back to Scoreboard](README.md) · [Live Dashboard](https://samtowne.github.io/Jed-vs-the-market/) · **Model:** `ollama:qwen3:8b` · **Updated:** `2026-12-25`

## 1. The Rules (Plumber Cashflow & Guardrails)
- **Starting Stake:** $100,000 inheritance on Day 1.
- **Monthly Contribution:** $2,000.00/month deposited on the 1st of each month into Jed and each shadow index.
- **Total Contributed Since 2026-12-24:** $100,000.00.
- **Cash:** No mandatory cash floor—the AI can stay fully invested or hold cash whenever it chooses. Current cash: **$2,240.00 (2.3%)**.
- **1 Batch Per Day Cap:** At most one batch of trades per calendar day. Most days, doing nothing is fine—every research run still writes an entry to `data/jed_log.jsonl`.
- **Report Card:** Unlocks on Day 30 (currently Day 2).

## 2. The Pipeline (Karpathy Autoresearch)
`$100k + $2,000/month` → `Dated Fundamentals & SEC Filings` → `Karpathy Autoresearch Loop (StockAlphaNet (~114k PyTorch ResNet))` → `Decide (Any Stock/ETF/SPY or Hold Cash) & Log Every Run` → `Score vs. SPY`

Each run follows Karpathy's `autoresearch` loop (`program.md` + `train.py` + locked `src/eval_harness.py`): the agent proposes a hypothesis, edits the sandboxed strategy module, evaluates it strictly out-of-sample against `SPY` with zero lookahead, keeps improvements (reverting losers), and logs research notes to `data/research_notes.jsonl` and `data/results.tsv`. Jed can pick any stock or ETF (including `SPY`) or hold cash, speaking in plumber talk on the front page.

### Latest Autoresearch Results
- **DISCARDED — StockAlphaNet (~114k PyTorch ResNet)** (score -999.0): Autoresearch error (TimeoutError: timed out); kept incumbent.
- **DISCARDED — StockAlphaNet (~114k PyTorch ResNet)** (score -999.0): Autoresearch error (TimeoutError: timed out); kept incumbent.
- **DISCARDED — StockAlphaNet+LighterResNet** (score -1.7825): DISCARDED StockAlphaNet+LighterResNet (score -1.7825 <= 4.6521). This minimal architectural change reduces complexity while preserving key features. If val_score improves, it validates that simpler models can outperform deeper architectures in this domain.
- **DISCARDED — StockAlphaNet+HigherSoftcap** (score -0.4868): DISCARDED StockAlphaNet+HigherSoftcap (score -0.4868 <= 4.6521). This tweak expands the prediction range, potentially capturing more alpha from top-performing stocks. If val_score improves, it validates the benefit of increased prediction flexibility without compromising risk control.
- **DISCARDED — StockAlphaNet+FocusHuber** (score -2.361): DISCARDED StockAlphaNet+FocusHuber (score -2.361 <= 4.6521). This tweak reduces the emphasis on rank correlation, potentially improving the model's ability to predict absolute returns. If val_score improves, it validates that direct return prediction is more effective than ranking-focused optimization for this dataset.

## 3. Jed's Research Log (Every Run, Trade or Hold)
- `2026-12-25` (Day 2) **Today: Jed did nothing.** *"Cash in the coffer, no moves today."* — Reviewed 16 tickers on 2026-12-25 (top 3Y model upside is KTOS (+39.6% to $46.90 from $33.60)). Held steady with $2,240.00 in cash.
- `2026-12-24` (Day 1) **Today: bought SNDK, SPY, GPK, MRVL, AVAV, COIN, VICR, SMTC, TER.** *"Bought a bunch, left enough for my next pipe fix."* — Reviewed 9 tickers on 2026-12-24 (top 3Y model upside is COIN (+36.6% to $138.04 from $101.09)). Executed: BUY SNDK ($22,000), BUY SPY ($15,000), BUY GPK ($9,980), BUY MRVL ($9,670), BUY AVAV ($9,210), BUY COIN ($8,430), BUY VICR ($8,130), BUY SMTC ($7,860), BUY TER ($7,480).

## 4. Full Benchmark Comparison (SPY, QQQ, DIA)
| Account / Benchmark | Value | Return | vs. Jed ($) |
|---|---:|---:|---:|
| **Jed's Portfolio** | **$98,807.13** | **-1.19%** | — |
| SPY (Same Deposits) | $100,207.12 | +0.21% | -$1,399.99 |
| QQQ (Same Deposits) | $99,810.89 | -0.19% | -$1,003.76 |
| DIA (Same Deposits) | $100,352.06 | +0.35% | -$1,544.93 |

## 5. Detailed Holdings Ledger (Exact Shares & Cost Basis)
| Holding | Shares | Avg Cost | Current | Value | P&L |
|---|---:|---:|---:|---:|---:|
| **SNDK** | 242.75 | $90.63 | $87.46 | $21,230.71 | -$769.51 (-3.50%) |
| **SPY** | 20.31 | $738.57 | $740.23 | $15,033.61 | +$33.71 (+0.22%) |
| **GPK** | 949.12 | $10.52 | $10.71 | $10,165.08 | +$180.33 (+1.81%) |
| **MRVL** | 59.29 | $163.09 | $160.61 | $9,523.07 | -$147.04 (-1.52%) |
| **AVAV** | 67.23 | $137.00 | $135.39 | $9,101.77 | -$108.23 (-1.18%) |
| **COIN** | 83.39 | $101.09 | $101.72 | $8,482.54 | +$52.54 (+0.62%) |
| **VICR** | 61.39 | $132.44 | $130.57 | $8,015.21 | -$114.79 (-1.41%) |
| **SMTC** | 68.41 | $114.89 | $112.11 | $7,669.81 | -$190.19 (-2.42%) |
| **TER** | 33.33 | $224.39 | $220.35 | $7,345.33 | -$134.67 (-1.80%) |
| **CASH (USD)** | — | $1.00 | $1.00 | $2,240.00 (2.3%) | — |
| **TOTAL PORTFOLIO** | — | — | — | **$98,807.13** | **-1.19%** |

## 6. Recent Trade History (Last 15 Trades)
- `2026-12-24` **BUY TER**: 33.3348 shares @ $224.39 ($7,480.00) [`ollama:qwen3:8b`] — *Allocated 7.5% per active train.py autoresearch strategy.*
- `2026-12-24` **BUY SMTC**: 68.4133 shares @ $114.89 ($7,860.00) [`ollama:qwen3:8b`] — *Allocated 7.9% per active train.py autoresearch strategy.*
- `2026-12-24` **BUY VICR**: 61.3863 shares @ $132.44 ($8,130.00) [`ollama:qwen3:8b`] — *Allocated 8.1% per active train.py autoresearch strategy.*
- `2026-12-24` **BUY COIN**: 83.3910 shares @ $101.09 ($8,430.00) [`ollama:qwen3:8b`] — *Allocated 8.4% per active train.py autoresearch strategy.*
- `2026-12-24` **BUY AVAV**: 67.2263 shares @ $137.00 ($9,210.00) [`ollama:qwen3:8b`] — *Allocated 9.2% per active train.py autoresearch strategy.*
- `2026-12-24` **BUY MRVL**: 59.2931 shares @ $163.09 ($9,670.00) [`ollama:qwen3:8b`] — *Allocated 9.7% per active train.py autoresearch strategy.*
- `2026-12-24` **BUY GPK**: 949.1203 shares @ $10.52 ($9,980.00) [`ollama:qwen3:8b`] — *Allocated 10.0% per active train.py autoresearch strategy.*
- `2026-12-24` **BUY SPY**: 20.3094 shares @ $738.58 ($15,000.00) [`ollama:qwen3:8b`] — *Allocated 15.0% per active train.py autoresearch strategy.*
- `2026-12-24` **BUY SNDK**: 242.7476 shares @ $90.63 ($22,000.00) [`ollama:qwen3:8b`] — *Allocated 22.0% per active train.py autoresearch strategy.*

## 7. Prediction Ledger Status
- **Matured predictions:** 0 · **In-flight predictions:** 100
- Raw receipts: `data/jed_portfolio.json` · `data/jed_log.jsonl` · `data/jed_trades.jsonl` · `data/predictions.jsonl` · `data/accuracy_matrix.json`

> [!WARNING]
> **NOT FINANCIAL ADVICE: Jed is a simulation and an open-source experiment. Do not bet your plumbing money based on a local LLM.**

# How Jed vs. The Market Works

[← Back to Scoreboard](README.md) · [Live Dashboard](https://samtowne.github.io/Jed-vs-the-market/) · **Model:** `ollama:qwen3:8b` · **Updated:** `2026-12-24`

## 1. The Rules (Plumber Cashflow & Guardrails)
- **Starting Stake:** $100,000 inheritance on Day 1.
- **Monthly Contribution:** $2,000.00/month deposited on the 1st of each month into Jed and each shadow index.
- **Total Contributed Since 2026-12-24:** $100,000.00.
- **Cash:** No mandatory cash floor—the AI can stay fully invested or hold cash whenever it chooses. Current cash: **$2,240.00 (2.2%)**.
- **1 Batch Per Day Cap:** At most one batch of trades per calendar day. Most days, doing nothing is fine—every research run still writes an entry to `data/jed_log.jsonl`.
- **Report Card:** Unlocks on Day 30 (currently Day 1).

## 2. The Pipeline (Karpathy Autoresearch)
`$100k + $2,000/month` → `Dated Fundamentals & SEC Filings` → `Karpathy Autoresearch Loop (StockAlphaNet (~114k PyTorch ResNet))` → `Decide (Any Stock/ETF/SPY or Hold Cash) & Log Every Run` → `Score vs. SPY`

Each run follows Karpathy's `autoresearch` loop (`program.md` + `train.py` + locked `src/eval_harness.py`): the agent proposes a hypothesis, edits the sandboxed strategy module, evaluates it strictly out-of-sample against `SPY` with zero lookahead, keeps improvements (reverting losers), and logs research notes to `data/research_notes.jsonl` and `data/results.tsv`. Jed can pick any stock or ETF (including `SPY`) or hold cash, speaking in plumber talk on the front page.

### Latest Autoresearch Results
- **DISCARDED — StockAlphaNet+RankBoost** (score -2.637): DISCARDED StockAlphaNet+RankBoost (score -2.637 <= 2.4337). Increasing rank correlation loss weight may improve the model's ability to distinguish top-performing assets, potentially leading to higher excess returns with minimal code change.
- **DISCARDED — StockAlphaNet+HigherSoftcap** (score -3.3871): DISCARDED StockAlphaNet+HigherSoftcap (score -3.3871 <= 2.4337). Minimal code change (single hyperparameter adjustment) that could improve weight allocation flexibility. If val_score improves, this suggests the model's capacity constraints were limiting excess returns.
- **DISCARDED — StockAlphaNet+AggressiveAllocation** (score -2.2069): DISCARDED StockAlphaNet+AggressiveAllocation (score -2.2069 <= 2.4337). This minimal code change increases portfolio concentration in top assets, potentially boosting excess returns. If val_score improves, it suggests the model's allocation constraints were limiting performance.

## 3. Jed's Research Log (Every Run, Trade or Hold)
- `2026-12-24` (Day 1) **Today: bought SNDK, SPY, GPK, MRVL, AVAV, COIN, VICR, SMTC, TER.** *"Bought a bunch, left enough for my next pipe fix."* — Reviewed 9 tickers on 2026-12-24 (top 3Y model upside is COIN (+36.6% to $138.04 from $101.09)). Executed: BUY SNDK ($22,000), BUY SPY ($15,000), BUY GPK ($9,980), BUY MRVL ($9,670), BUY AVAV ($9,210), BUY COIN ($8,430), BUY VICR ($8,130), BUY SMTC ($7,860), BUY TER ($7,480).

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
| **SNDK** | 242.75 | $90.63 | $90.63 | $22,000.00 | -$0.22 (-0.00%) |
| **SPY** | 20.31 | $738.57 | $738.58 | $15,000.00 | +$0.10 (+0.00%) |
| **GPK** | 949.12 | $10.52 | $10.52 | $9,980.00 | -$4.75 (-0.05%) |
| **MRVL** | 59.29 | $163.09 | $163.09 | $9,670.00 | -$0.11 (-0.00%) |
| **AVAV** | 67.23 | $137.00 | $137.00 | $9,210.00 | +$0.00 (+0.00%) |
| **COIN** | 83.39 | $101.09 | $101.09 | $8,430.00 | +$0.00 (+0.00%) |
| **VICR** | 61.39 | $132.44 | $132.44 | $8,130.00 | +$0.00 (+0.00%) |
| **SMTC** | 68.41 | $114.89 | $114.89 | $7,860.00 | +$0.00 (+0.00%) |
| **TER** | 33.33 | $224.39 | $224.39 | $7,480.00 | +$0.00 (+0.00%) |
| **CASH (USD)** | — | $1.00 | $1.00 | $2,240.00 (2.2%) | — |
| **TOTAL PORTFOLIO** | — | — | — | **$100,000.00** | **+0.00%** |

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
- **Matured predictions:** 0 · **In-flight predictions:** 36
- Raw receipts: `data/jed_portfolio.json` · `data/jed_log.jsonl` · `data/jed_trades.jsonl` · `data/predictions.jsonl` · `data/accuracy_matrix.json`

> [!WARNING]
> **NOT FINANCIAL ADVICE: Jed is a simulation and an open-source experiment. Do not bet your plumbing money based on a local LLM.**

# How Jed vs. The Market Works

[← Back to Scoreboard](README.md) · [Live Dashboard](https://samtowne.github.io/Jed-vs-the-market/) · **Model:** `ollama:qwen3:8b` · **Updated:** `2026-12-28`

## 1. The Rules (Plumber Cashflow & Guardrails)
- **Starting Stake:** $100,000 inheritance on Day 1.
- **Monthly Contribution:** $2,000.00/month deposited on the 1st of each month into Jed and each shadow index.
- **Total Contributed Since 2026-12-24:** $100,000.00.
- **Cash:** No mandatory cash floor—the AI can stay fully invested or hold cash whenever it chooses. Current cash: **$0.00 (0.0%)**.
- **1 Batch Per Day Cap:** At most one batch of trades per calendar day. Most days, doing nothing is fine—every research run still writes an entry to `data/jed_log.jsonl`.
- **Report Card:** Unlocks on Day 30 (currently Day 5).

## 2. The Pipeline (Karpathy Autoresearch)
`$100k + $2,000/month` → `Russell 1000 Price Features (locked prepare.py)` → `Karpathy Autoresearch (train.py → data/model.pt)` → `model.pt Target Weights + Fundamentals + Qwen Veto` → `Score vs. SPY`

Read-only `prepare.py` downloads 5 years of Russell 1000 + core ETF prices and builds 16 strictly causal features (zero lookahead). Overnight, the Karpathy `autoresearch` loop (`program.md`) proposes single-hypothesis edits to `train.py`, trains `StockAlphaNet` under a fixed time budget, and evaluates out-of-sample excess return vs. `SPY`—promoting new weights to `data/model.pt` only when `val_score` improves, and reverting everything else. All experiments are logged in `data/results.tsv` and `data/research_notes.jsonl`.

### Overnight Experiment Summary (`2026-12-28`)
- **Experiments Run:** 48 (243 all-time, 20 kept all-time)
- **Incumbent Weight Updates:** **7 kept — updated `train.py` & promoted new weights to `data/model.pt`**
- **Rejected:** 13 discarded · 28 timeouts/errors
- **OOS Val Score:** `-1.0397 → +2.8591` (`+0.90%` excess vs. SPY · `69.6%` beat-SPY rate)

#### Experiments That Updated Incumbent Weights
| Exp | Variant | Hypothesis | Val Score | Excess vs. SPY | Beat SPY |
|---:|---|---|---|---:|---:|
| #1 | `StockAlphaNet+TopKExpand` | Increasing the top_k from 16 to 32 allows the model to include more top-performing stocks in the portfolio, enhancing excess returns through broader diversification and capturing more of the high-performing assets. | `-1.0397 → +0.2661` | +0.32% | 52.2% |
| #2 | `StockAlphaNet+RankTune` | Reducing the rank_loss_weight from 0.9 to 0.8 balances the Huber loss and rank correlation, improving generalization without overfitting. | `+0.2661 → +0.9600` | +0.31% | 56.5% |
| #7 | `StockAlphaNet+RankTune` | Increasing the rank_loss_weight from 0.8 to 0.85 emphasizes rank correlation more than Huber loss, directly improving excess returns over SPY while maintaining model simplicity. | `+0.9600 → +1.1422` | +0.49% | 56.5% |
| #19 | `StockAlphaNet+TopKExpand` | Increasing the top_k from 32 to 64 allows the model to consider more stocks in the portfolio, potentially improving diversification and excess returns over SPY while maintaining model simplicity. | `+1.1422 → +1.3268` | +1.11% | 52.2% |
| #24 | `StockAlphaNet+TopKRankBoost` | Combining top_k expansion with enhanced rank correlation loss emphasizes diversification and relative performance, directly boosting excess returns over SPY. | `+1.3268 → +2.6025` | +0.65% | 69.6% |
| #25 | `StockAlphaNet+SoftcapBoost` | Increasing the softcap from 0.75 to 1.0 allows the model to output higher weight allocations, enhancing the portfolio's ability to capture high-impact stocks while maintaining parameter efficiency. | `+2.6025 → +2.6047` | +0.65% | 69.6% |
| #27 | `StockAlphaNet+RankBoost` | Increasing rank_loss_weight to 1.0 emphasizes rank correlation, directly boosting excess returns over SPY while maintaining parameter efficiency. | `+2.6047 → +2.8591` | +0.90% | 69.6% |

<details>
<summary>Sample discarded experiments from 2026-12-28 (last 5)</summary>

- **Exp #38 · `StockAlphaNet+RankBoost`** (score `+0.8794`): Increasing the rank loss weight from 1.0 to 1.5 amplifies the model's focus on cross-sectional ranking, improving its ability to distinguish high-performing stocks from SPY while maintaining robustness to outliers through the existing Huber loss.
- **Exp #32 · `StockAlphaNet+MaxWeightBoost`** (score `+1.9699`): Increasing max_single_weight to 0.3 allows the model to allocate more weight to high-impact stocks, enhancing excess returns over SPY while maintaining parameter efficiency.
- **Exp #29 · `StockAlphaNet+TopKExpand4`** (score `+2.3523`): Expanding top_k to 256 allows the model to consider more stocks in the portfolio, enhancing diversification and excess returns without adding parameters.
- **Exp #23 · `StockAlphaNet+TopKExpand2`** (score `+1.2623`): Increasing the top_k from 64 to 128 allows the model to consider more stocks in the portfolio, enhancing diversification and excess returns while maintaining parameter efficiency.
- **Exp #21 · `StockAlphaNet+MaxWeightTune`** (score `+1.0375`): Allowing larger individual stock allocations by increasing max_single_weight from 0.25 to 0.3, enhancing the model's ability to capture high-impact stocks while maintaining portfolio diversity.

</details>

## 3. Model Signal vs. Jed's Portfolio (Decision Audit)
Before Jed decides whether to trade, `run_daily.py` runs inference with the active `data/model.pt` checkpoint across the Russell 1000 to compute target portfolio weights, fetches dated fundamentals & SEC filings for those picks plus current holdings, and hands both to `ollama:qwen3:8b`—which keeps final veto power to adopt, trim, or hold steady.

- **Active Checkpoint:** `data/model.pt` (`503e1a676f03`) · **OOS Val Score:** `2.8591`
- **Today's Decision Path:** Qwen LLM (veto-enabled)

| Ticker | `model.pt` Target | Jed Actual | Delta | Status |
|---|---:|---:|---:|---|
| **SPY** | 25.0% | 15.3% | -9.7% | Underweight vs. model |
| **SNDK** | 0.0% | 21.6% | +21.6% | Held (outside today's top-K) |
| **GPK** | 0.0% | 10.3% | +10.3% | Held (outside today's top-K) |
| **MRVL** | 0.0% | 9.7% | +9.7% | Held (outside today's top-K) |
| **AVAV** | 0.0% | 9.1% | +9.1% | Held (outside today's top-K) |
| **COIN** | 0.0% | 8.3% | +8.3% | Held (outside today's top-K) |
| **VICR** | 0.0% | 8.1% | +8.1% | Held (outside today's top-K) |
| **SMTC** | 0.0% | 7.6% | +7.6% | Held (outside today's top-K) |
| **TER** | 0.0% | 7.6% | +7.6% | Held (outside today's top-K) |
| **AMKR** | 0.0% | 2.3% | +2.3% | Held (outside today's top-K) |

## 4. Jed's Research Log (Every Run, Trade or Hold)
- `2026-12-28` (Day 5) **Today: Jed did nothing.** *"No cash, no moves—wrench in the bag today."* — Reviewed model's SPY 25% target weight and watchlist 3Y targets. No trades executed due to zero available cash; portfolio rebalancing requires selling existing positions, which is not justified without new capital.
- `2026-12-27` (Day 4) **Today: bought AMKR.** *"Gonna need a bigger wrench to catch up to SPY—AMKR’s my last hope."* — Rebalanced toward AMKR (37.3% 3Y upside) and COIN (36.3% 3Y upside) despite model weights, as autoresearch adjustments suggest model instability. Prioritized highest-margin opportunities with $2240.
- `2026-12-26` (Day 3) **Today: Jed did nothing.** *"Left the wrench in the bag, SPY's got the lead."* — Reviewed model weights and watchlist 3Y targets; discarded model weights due to recent autoresearch errors. Prioritized high-upside watchlist stocks but available cash ($2240) insufficient to meaningfully impact portfolio without overcommitting.
- `2026-12-25` (Day 2) **Today: Jed did nothing.** *"Cash in the coffer, no moves today."* — Reviewed 16 tickers on 2026-12-25 (top 3Y model upside is KTOS (+39.6% to $46.90 from $33.60)). Held steady with $2,240.00 in cash.
- `2026-12-24` (Day 1) **Today: bought SNDK, SPY, GPK, MRVL, AVAV, COIN, VICR, SMTC, TER.** *"Bought a bunch, left enough for my next pipe fix."* — Reviewed 9 tickers on 2026-12-24 (top 3Y model upside is COIN (+36.6% to $138.04 from $101.09)). Executed: BUY SNDK ($22,000), BUY SPY ($15,000), BUY GPK ($9,980), BUY MRVL ($9,670), BUY AVAV ($9,210), BUY COIN ($8,430), BUY VICR ($8,130), BUY SMTC ($7,860), BUY TER ($7,480).

## 5. Full Benchmark Comparison (SPY, QQQ, DIA)
| Account / Benchmark | Value | Return | vs. Jed ($) |
|---|---:|---:|---:|
| **Jed's Portfolio** | **$97,800.59** | **-2.20%** | — |
| SPY (Same Deposits) | $100,005.41 | +0.01% | -$2,204.82 |
| QQQ (Same Deposits) | $99,426.06 | -0.57% | -$1,625.47 |
| DIA (Same Deposits) | $100,342.09 | +0.34% | -$2,541.50 |

## 6. Detailed Holdings Ledger (Exact Shares & Cost Basis)
| Holding | Shares | Avg Cost | Current | Value | P&L |
|---|---:|---:|---:|---:|---:|
| **SNDK** | 242.75 | $90.63 | $87.10 | $21,143.32 | -$856.90 (-3.89%) |
| **SPY** | 20.31 | $738.57 | $738.11 | $14,990.56 | -$9.34 (-0.06%) |
| **GPK** | 949.12 | $10.52 | $10.65 | $10,112.88 | +$128.13 (+1.28%) |
| **MRVL** | 59.29 | $163.09 | $159.61 | $9,463.77 | -$206.34 (-2.13%) |
| **AVAV** | 67.23 | $137.00 | $132.02 | $8,875.21 | -$334.79 (-3.64%) |
| **COIN** | 83.39 | $101.09 | $97.80 | $8,155.64 | -$274.36 (-3.25%) |
| **VICR** | 61.39 | $132.44 | $128.72 | $7,901.95 | -$228.05 (-2.81%) |
| **SMTC** | 68.41 | $114.89 | $109.02 | $7,458.41 | -$401.59 (-5.11%) |
| **TER** | 33.33 | $224.39 | $223.41 | $7,447.50 | -$32.50 (-0.43%) |
| **AMKR** | 73.25 | $30.58 | $30.73 | $2,251.35 | +$11.35 (+0.51%) |
| **CASH (USD)** | — | $1.00 | $1.00 | $0.00 (0.0%) | — |
| **TOTAL PORTFOLIO** | — | — | — | **$97,800.59** | **-2.20%** |

## 7. Recent Trade History (Last 15 Trades)
- `2026-12-27` **BUY AMKR**: 73.2505 shares @ $30.58 ($2,240.00) [`ollama:qwen3:8b`] — *37.3% 3Y upside to $41.98 with 11.06x Fwd P/E, highest margin of safety in watchlist*
- `2026-12-24` **BUY TER**: 33.3348 shares @ $224.39 ($7,480.00) [`ollama:qwen3:8b`] — *Allocated 7.5% per active train.py autoresearch strategy.*
- `2026-12-24` **BUY SMTC**: 68.4133 shares @ $114.89 ($7,860.00) [`ollama:qwen3:8b`] — *Allocated 7.9% per active train.py autoresearch strategy.*
- `2026-12-24` **BUY VICR**: 61.3863 shares @ $132.44 ($8,130.00) [`ollama:qwen3:8b`] — *Allocated 8.1% per active train.py autoresearch strategy.*
- `2026-12-24` **BUY COIN**: 83.3910 shares @ $101.09 ($8,430.00) [`ollama:qwen3:8b`] — *Allocated 8.4% per active train.py autoresearch strategy.*
- `2026-12-24` **BUY AVAV**: 67.2263 shares @ $137.00 ($9,210.00) [`ollama:qwen3:8b`] — *Allocated 9.2% per active train.py autoresearch strategy.*
- `2026-12-24` **BUY MRVL**: 59.2931 shares @ $163.09 ($9,670.00) [`ollama:qwen3:8b`] — *Allocated 9.7% per active train.py autoresearch strategy.*
- `2026-12-24` **BUY GPK**: 949.1203 shares @ $10.52 ($9,980.00) [`ollama:qwen3:8b`] — *Allocated 10.0% per active train.py autoresearch strategy.*
- `2026-12-24` **BUY SPY**: 20.3094 shares @ $738.58 ($15,000.00) [`ollama:qwen3:8b`] — *Allocated 15.0% per active train.py autoresearch strategy.*
- `2026-12-24` **BUY SNDK**: 242.7476 shares @ $90.63 ($22,000.00) [`ollama:qwen3:8b`] — *Allocated 22.0% per active train.py autoresearch strategy.*

## 8. Prediction Ledger Status
- **Matured predictions:** 0 · **In-flight predictions:** 192
- Raw receipts: `data/jed_portfolio.json` · `data/jed_log.jsonl` · `data/jed_trades.jsonl` · `data/results.tsv` · `data/research_notes.jsonl` · `data/predictions.jsonl`

> [!WARNING]
> **NOT FINANCIAL ADVICE: Jed is a simulation and an open-source experiment. Do not bet your plumbing money based on a local LLM.**

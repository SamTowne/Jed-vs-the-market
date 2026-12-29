# How Jed vs. The Market Works

[← Back to Scoreboard](README.md) · [Live Dashboard](https://samtowne.github.io/Jed-vs-the-market/) · **Model:** `ollama:qwen3:8b` · **Updated:** `2026-12-29`

## 1. The Rules (Plumber Cashflow & Guardrails)
- **Starting Stake:** $100,000 inheritance on Day 1.
- **Monthly Contribution:** $2,000.00/month deposited on the 1st of each month into Jed and each shadow index.
- **Total Contributed Since 2026-12-24:** $100,000.00.
- **Cash:** No mandatory cash floor—the AI can stay fully invested or hold cash whenever it chooses. Current cash: **$0.00 (0.0%)**.
- **1 Batch Per Day Cap:** At most one batch of trades per calendar day. Most days, doing nothing is fine—every research run still writes an entry to `data/jed_log.jsonl`.
- **Report Card:** Unlocks on Day 30 (currently Day 6).

## 2. The Pipeline (Karpathy Autoresearch)
`$100k + $2,000/month` → `Russell 1000 Price Features (locked prepare.py)` → `Karpathy Autoresearch (train.py → data/model.pt)` → `model.pt Target Weights + Fundamentals + Qwen Veto` → `Score vs. SPY`

Read-only `prepare.py` downloads 5 years of Russell 1000 + core ETF prices and builds 16 strictly causal features (zero lookahead). Overnight, the Karpathy `autoresearch` loop (`program.md`) proposes single-hypothesis edits to `train.py`, trains `StockAlphaNet` under a fixed time budget, and evaluates out-of-sample excess return vs. `SPY`—promoting new weights to `data/model.pt` only when `val_score` improves, and reverting everything else. All experiments are logged in `data/results.tsv` and `data/research_notes.jsonl`.

### Overnight Experiment Summary (`2026-12-28`)
- **Experiments Run:** 96 (291 all-time, 24 kept all-time)
- **Incumbent Weight Updates:** **11 kept — updated `train.py` & promoted new weights to `data/model.pt`**
- **Rejected:** 34 discarded · 51 timeouts/errors
- **OOS Val Score:** `-1.0397 → +2.2059` (`+0.68%` excess vs. SPY · `65.2%` beat-SPY rate)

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
| #5 | `StockAlphaNet+RankBoost` | Increasing the rank_loss_weight from 1.0 to 2.0 emphasizes rank correlation loss, improving the model's ability to generate higher excess returns by better capturing relative asset performance. | `+0.1049 → +1.4462` | +0.36% | 60.9% |
| #7 | `StockAlphaNet+RankBoost` | Increasing the rank_loss_weight from 2.0 to 3.0 further emphasizes rank correlation loss, enhancing the model's focus on relative asset performance and potentially improving excess return generation. | `+1.4462 → +1.6437` | +0.56% | 60.9% |
| #41 | `StockAlphaNet+MLPBoost` | Increasing the MLP multiplier from 1 to 2 enhances model capacity to capture complex feature interactions, potentially improving out-of-sample ranking precision without significantly increasing parameters. | `+1.6437 → +1.6573` | +0.14% | 65.2% |
| #46 | `StockAlphaNet+RankBoost` | Increasing the rank_loss_weight from 3.0 to 4.0 emphasizes ranking accuracy, potentially improving out-of-sample performance while maintaining generalization through balanced loss weighting. | `+1.6573 → +2.2059` | +0.68% | 65.2% |

<details>
<summary>Sample discarded experiments from 2026-12-28 (last 5)</summary>

- **Exp #48 · `StockAlphaNet+SoftcapBoost`** (score `+0.9490`): Increasing the softcap from 1.0 to 1.5 allows the model to capture more extreme prediction ranges, potentially improving ranking precision while maintaining huber loss stability through tanh compression.
- **Exp #45 · `StockAlphaNet+DeeperResiduals`** (score `+0.5202`): Increasing the number of residual blocks from 4 to 5 enhances model capacity to capture complex patterns, improving out-of-sample ranking without excessive parameter growth.
- **Exp #44 · `StockAlphaNet+RankTune`** (score `+1.0506`): Reducing rank_loss_weight from 3.0 to 2.0 balances huber loss and rank correlation, improving generalization without overfitting.
- **Exp #43 · `StockAlphaNet+ExtendedWarmup`** (score `+0.9940`): Extending the warmup period to 30% of the time budget allows the model to stabilize learning dynamics earlier, potentially improving convergence and out-of-sample performance.
- **Exp #42 · `StockAlphaNet+MLPBoost`** (score `+0.5651`): Increasing the MLP multiplier from 2 to 3 enhances model capacity to capture complex feature interactions, potentially improving out-of-sample ranking precision while maintaining parameter efficiency through residual connections and RMSNorm.

</details>

## 3. Model Signal vs. Jed's Portfolio (Decision Audit)
Before Jed decides whether to trade, `run_daily.py` runs inference with the active `data/model.pt` checkpoint across the Russell 1000 to compute target portfolio weights, fetches dated fundamentals & SEC filings for those picks plus current holdings, and hands both to `ollama:qwen3:8b`—which keeps final veto power to adopt, trim, or hold steady.

- **Active Checkpoint:** `data/model.pt` (`aed446e12d4e`) · **OOS Val Score:** `2.2059`
- **Today's Decision Path:** Qwen LLM (veto-enabled)

| Ticker | `model.pt` Target | Jed Actual | Delta | Status |
|---|---:|---:|---:|---|
| **SPY** | 25.0% | 15.3% | -9.7% | Underweight vs. model |
| **HIMS** | 2.6% | 0.0% | -2.6% | Vetoed / not bought |
| **AMKR** | 2.1% | 2.3% | +0.3% | Aligned with model |
| **SNDK** | 0.0% | 21.7% | +21.7% | Held (outside today's top-K) |
| **GPK** | 0.0% | 10.2% | +10.2% | Held (outside today's top-K) |
| **MRVL** | 0.0% | 9.8% | +9.8% | Held (outside today's top-K) |
| **AVAV** | 0.0% | 8.9% | +8.9% | Held (outside today's top-K) |
| **COIN** | 0.0% | 8.3% | +8.3% | Held (outside today's top-K) |
| **VICR** | 0.0% | 8.1% | +8.1% | Held (outside today's top-K) |
| **TER** | 0.0% | 7.7% | +7.7% | Held (outside today's top-K) |
| **SMTC** | 0.0% | 7.6% | +7.6% | Held (outside today's top-K) |

## 4. Jed's Research Log (Every Run, Trade or Hold)
- `2026-12-29` (Day 6) **Today: Jed did nothing.** *"Leaving the wrench in the bag today—no need to chase the market."* — Reviewed model target weights for HIMS, AMKR, and SPY alongside watchlist valuations. No available cash to execute new positions, so no trades today.
- `2026-12-28` (Day 5) **Today: Jed did nothing.** *"No cash, no moves—wrench in the bag today."* — Reviewed model's SPY 25% target weight and watchlist 3Y targets. No trades executed due to zero available cash; portfolio rebalancing requires selling existing positions, which is not justified without new capital.
- `2026-12-27` (Day 4) **Today: bought AMKR.** *"Gonna need a bigger wrench to catch up to SPY—AMKR’s my last hope."* — Rebalanced toward AMKR (37.3% 3Y upside) and COIN (36.3% 3Y upside) despite model weights, as autoresearch adjustments suggest model instability. Prioritized highest-margin opportunities with $2240.
- `2026-12-26` (Day 3) **Today: Jed did nothing.** *"Left the wrench in the bag, SPY's got the lead."* — Reviewed model weights and watchlist 3Y targets; discarded model weights due to recent autoresearch errors. Prioritized high-upside watchlist stocks but available cash ($2240) insufficient to meaningfully impact portfolio without overcommitting.
- `2026-12-25` (Day 2) **Today: Jed did nothing.** *"Cash in the coffer, no moves today."* — Reviewed 16 tickers on 2026-12-25 (top 3Y model upside is KTOS (+39.6% to $46.90 from $33.60)). Held steady with $2,240.00 in cash.
- `2026-12-24` (Day 1) **Today: bought SNDK, SPY, GPK, MRVL, AVAV, COIN, VICR, SMTC, TER.** *"Bought a bunch, left enough for my next pipe fix."* — Reviewed 9 tickers on 2026-12-24 (top 3Y model upside is COIN (+36.6% to $138.04 from $101.09)). Executed: BUY SNDK ($22,000), BUY SPY ($15,000), BUY GPK ($9,980), BUY MRVL ($9,670), BUY AVAV ($9,210), BUY COIN ($8,430), BUY VICR ($8,130), BUY SMTC ($7,860), BUY TER ($7,480).

## 5. Full Benchmark Comparison (SPY, QQQ, DIA)
| Account / Benchmark | Value | Return | vs. Jed ($) |
|---|---:|---:|---:|
| **Jed's Portfolio** | **$98,205.02** | **-1.79%** | — |
| SPY (Same Deposits) | $99,983.75 | -0.02% | -$1,778.73 |
| QQQ (Same Deposits) | $99,492.77 | -0.51% | -$1,287.75 |
| DIA (Same Deposits) | $100,262.55 | +0.26% | -$2,057.53 |

## 6. Detailed Holdings Ledger (Exact Shares & Cost Basis)
| Holding | Shares | Avg Cost | Current | Value | P&L |
|---|---:|---:|---:|---:|---:|
| **SNDK** | 242.75 | $90.63 | $87.70 | $21,288.97 | -$711.25 (-3.23%) |
| **SPY** | 20.31 | $738.57 | $738.58 | $15,000.10 | +$0.20 (+0.00%) |
| **GPK** | 949.12 | $10.52 | $10.56 | $10,022.71 | +$37.96 (+0.38%) |
| **MRVL** | 59.29 | $163.09 | $161.91 | $9,600.15 | -$69.96 (-0.72%) |
| **AVAV** | 67.23 | $137.00 | $130.62 | $8,780.76 | -$429.24 (-4.66%) |
| **COIN** | 83.39 | $101.09 | $98.08 | $8,178.99 | -$251.01 (-2.98%) |
| **VICR** | 61.39 | $132.44 | $129.56 | $7,953.21 | -$176.79 (-2.17%) |
| **SMTC** | 68.41 | $114.89 | $109.57 | $7,496.04 | -$363.96 (-4.63%) |
| **TER** | 33.33 | $224.39 | $228.06 | $7,602.34 | +$122.34 (+1.64%) |
| **AMKR** | 73.25 | $30.58 | $31.15 | $2,281.75 | +$41.75 (+1.86%) |
| **CASH (USD)** | — | $1.00 | $1.00 | $0.00 (0.0%) | — |
| **TOTAL PORTFOLIO** | — | — | — | **$98,205.02** | **-1.79%** |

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
- **Matured predictions:** 0 · **In-flight predictions:** 236
- Raw receipts: `data/jed_portfolio.json` · `data/jed_log.jsonl` · `data/jed_trades.jsonl` · `data/results.tsv` · `data/research_notes.jsonl` · `data/predictions.jsonl`

> [!WARNING]
> **NOT FINANCIAL ADVICE: Jed is a simulation and an open-source experiment. Do not bet your plumbing money based on a local LLM.**

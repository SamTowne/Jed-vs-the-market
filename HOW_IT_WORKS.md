# How Jed vs. The Market Works

[← Back to Scoreboard](README.md) · [Live Dashboard](https://samtowne.github.io/Jed-vs-the-market/) · **Model:** `ollama:qwen3:8b` · **Updated:** `2026-12-27`

## 1. The Rules (Plumber Cashflow & Guardrails)
- **Starting Stake:** $100,000 inheritance on Day 1.
- **Monthly Contribution:** $2,000.00/month deposited on the 1st of each month into Jed and each shadow index.
- **Total Contributed Since 2026-12-24:** $100,000.00.
- **Cash:** No mandatory cash floor—the AI can stay fully invested or hold cash whenever it chooses. Current cash: **$0.00 (0.0%)**.
- **1 Batch Per Day Cap:** At most one batch of trades per calendar day. Most days, doing nothing is fine—every research run still writes an entry to `data/jed_log.jsonl`.
- **Report Card:** Unlocks on Day 30 (currently Day 4).

## 2. The Pipeline (Karpathy Autoresearch)
`$100k + $2,000/month` → `Russell 1000 Price Features (locked prepare.py)` → `Karpathy Autoresearch (train.py → data/model.pt)` → `model.pt Target Weights + Fundamentals + Qwen Veto` → `Score vs. SPY`

Read-only `prepare.py` downloads 5 years of Russell 1000 + core ETF prices and builds 16 strictly causal features (zero lookahead). Overnight, the Karpathy `autoresearch` loop (`program.md`) proposes single-hypothesis edits to `train.py`, trains `StockAlphaNet` under a fixed time budget, and evaluates out-of-sample excess return vs. `SPY`—promoting new weights to `data/model.pt` only when `val_score` improves, and reverting everything else. All experiments are logged in `data/results.tsv` and `data/research_notes.jsonl`.

### Overnight Experiment Summary (`2026-12-27`)
- **Experiments Run:** 48 (195 all-time, 13 kept all-time)
- **Incumbent Weight Updates:** **1 kept — updated `train.py` & promoted new weights to `data/model.pt`**
- **Rejected:** 20 discarded · 27 timeouts/errors
- **OOS Val Score:** `-1.5051 → +2.2288` (`+1.14%` excess vs. SPY · `60.9%` beat-SPY rate)

#### Experiments That Updated Incumbent Weights
| Exp | Variant | Hypothesis | Val Score | Excess vs. SPY | Beat SPY |
|---:|---|---|---|---:|---:|
| #1 | `StockAlphaNet+RankFocus` | Increasing the rank loss weight to 0.9 emphasizes ranking precision, improving the model's ability to capture relative performance signals that drive excess returns. | `-1.5051 → +2.2288` | +1.14% | 60.9% |

<details>
<summary>Sample discarded experiments from 2026-12-27 (last 5)</summary>

- **Exp #47 · `StockAlphaNet+RankTune`** (score `+1.2735`): Reducing the rank_loss_weight from 0.9 to 0.7 balances the Huber loss and rank correlation, improving generalization without overfitting.
- **Exp #43 · `StockAlphaNet+RankFocus`** (score `+1.8873`): Increasing the rank_loss_weight to 1.0 emphasizes rank correlation over Huber loss, improving the model's focus on relative stock performance which directly impacts excess returns over SPY.
- **Exp #41 · `StockAlphaNet+SoftcapTune`** (score `+0.5898`): Increasing the softcap from 0.75 to 1.0 allows the model to predict higher return values, enhancing portfolio excess returns over SPY through unconstrained output range.
- **Exp #40 · `StockAlphaNet+RankTune`** (score `+0.1607`): Reducing the rank_loss_weight from 0.9 to 0.5 balances Huber loss and rank correlation, improving generalization without overfitting.
- **Exp #38 · `StockAlphaNet+LRRebalance`** (score `+0.7389`): Extending the warmup phase and shortening the warmdown phase (warmup_ratio=0.3, warmdown_ratio=0.2) improves early learning stability and late-stage convergence, enhancing generalization without increasing parameter count.

</details>

## 3. Model Signal vs. Jed's Portfolio (Decision Audit)
Before Jed decides whether to trade, `run_daily.py` runs inference with the active `data/model.pt` checkpoint across the Russell 1000 to compute target portfolio weights, fetches dated fundamentals & SEC filings for those picks plus current holdings, and hands both to `ollama:qwen3:8b`—which keeps final veto power to adopt, trim, or hold steady.

- **Active Checkpoint:** `data/model.pt` (`ce5db606abf1`) · **OOS Val Score:** `2.2288`
- **Today's Decision Path:** Qwen LLM (veto-enabled)

| Ticker | `model.pt` Target | Jed Actual | Delta | Status |
|---|---:|---:|---:|---|
| **SPY** | 15.0% | 15.2% | +0.2% | Aligned with model |
| **TREX** | 9.0% | 0.0% | -9.0% | Vetoed / not bought |
| **GPK** | 6.5% | 10.3% | +3.8% | Overweight vs. model |
| **BWXT** | 6.1% | 0.0% | -6.1% | Vetoed / not bought |
| **NVDA** | 6.0% | 0.0% | -6.0% | Vetoed / not bought |
| **SNDK** | 6.0% | 21.5% | +15.5% | Overweight vs. model |
| **IT** | 5.9% | 0.0% | -5.9% | Vetoed / not bought |
| **RRC** | 5.6% | 0.0% | -5.6% | Vetoed / not bought |
| **DLTR** | 5.6% | 0.0% | -5.6% | Vetoed / not bought |
| **VICR** | 4.9% | 8.1% | +3.2% | Overweight vs. model |
| **JLL** | 4.7% | 0.0% | -4.7% | Vetoed / not bought |
| **FORM** | 4.4% | 0.0% | -4.4% | Vetoed / not bought |
| **LRCX** | 4.3% | 0.0% | -4.3% | Vetoed / not bought |
| **ONTO** | 4.1% | 0.0% | -4.1% | Vetoed / not bought |
| **AMKR** | 4.0% | 2.3% | -1.8% | Aligned with model |
| **CLF** | 4.0% | 0.0% | -4.0% | Vetoed / not bought |
| **NTAP** | 3.9% | 0.0% | -3.9% | Vetoed / not bought |
| **MRVL** | 0.0% | 9.6% | +9.6% | Held (outside today's top-K) |
| **AVAV** | 0.0% | 9.2% | +9.2% | Held (outside today's top-K) |
| **COIN** | 0.0% | 8.6% | +8.6% | Held (outside today's top-K) |
| **SMTC** | 0.0% | 7.8% | +7.8% | Held (outside today's top-K) |
| **TER** | 0.0% | 7.4% | +7.4% | Held (outside today's top-K) |

## 4. Jed's Research Log (Every Run, Trade or Hold)
- `2026-12-27` (Day 4) **Today: bought AMKR.** *"Gonna need a bigger wrench to catch up to SPY—AMKR’s my last hope."* — Rebalanced toward AMKR (37.3% 3Y upside) and COIN (36.3% 3Y upside) despite model weights, as autoresearch adjustments suggest model instability. Prioritized highest-margin opportunities with $2240.
- `2026-12-26` (Day 3) **Today: Jed did nothing.** *"Left the wrench in the bag, SPY's got the lead."* — Reviewed model weights and watchlist 3Y targets; discarded model weights due to recent autoresearch errors. Prioritized high-upside watchlist stocks but available cash ($2240) insufficient to meaningfully impact portfolio without overcommitting.
- `2026-12-25` (Day 2) **Today: Jed did nothing.** *"Cash in the coffer, no moves today."* — Reviewed 16 tickers on 2026-12-25 (top 3Y model upside is KTOS (+39.6% to $46.90 from $33.60)). Held steady with $2,240.00 in cash.
- `2026-12-24` (Day 1) **Today: bought SNDK, SPY, GPK, MRVL, AVAV, COIN, VICR, SMTC, TER.** *"Bought a bunch, left enough for my next pipe fix."* — Reviewed 9 tickers on 2026-12-24 (top 3Y model upside is COIN (+36.6% to $138.04 from $101.09)). Executed: BUY SNDK ($22,000), BUY SPY ($15,000), BUY GPK ($9,980), BUY MRVL ($9,670), BUY AVAV ($9,210), BUY COIN ($8,430), BUY VICR ($8,130), BUY SMTC ($7,860), BUY TER ($7,480).

## 5. Full Benchmark Comparison (SPY, QQQ, DIA)
| Account / Benchmark | Value | Return | vs. Jed ($) |
|---|---:|---:|---:|
| **Jed's Portfolio** | **$98,807.13** | **-1.19%** | — |
| SPY (Same Deposits) | $100,207.12 | +0.21% | -$1,399.99 |
| QQQ (Same Deposits) | $99,810.89 | -0.19% | -$1,003.76 |
| DIA (Same Deposits) | $100,352.06 | +0.35% | -$1,544.93 |

## 6. Detailed Holdings Ledger (Exact Shares & Cost Basis)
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
| **AMKR** | 73.25 | $30.58 | $30.58 | $2,240.00 | +$0.00 (+0.00%) |
| **CASH (USD)** | — | $1.00 | $1.00 | $0.00 (0.0%) | — |
| **TOTAL PORTFOLIO** | — | — | — | **$98,807.13** | **-1.19%** |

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
- **Matured predictions:** 0 · **In-flight predictions:** 204
- Raw receipts: `data/jed_portfolio.json` · `data/jed_log.jsonl` · `data/jed_trades.jsonl` · `data/results.tsv` · `data/research_notes.jsonl` · `data/predictions.jsonl`

> [!WARNING]
> **NOT FINANCIAL ADVICE: Jed is a simulation and an open-source experiment. Do not bet your plumbing money based on a local LLM.**

# How Jed vs. The Market Works

[← Back to Scoreboard](README.md) · [Live Dashboard](https://samtowne.github.io/Jed-vs-the-market/) · **Model:** `ollama:qwen3:8b` · **Updated:** `2026-12-31`

## 1. The Rules (Plumber Cashflow & Guardrails)
- **Starting Stake:** $100,000 inheritance on Day 1.
- **Monthly Contribution:** $2,000.00/month deposited on the 1st of each month into Jed and each shadow index.
- **Total Contributed Since 2026-12-24:** $100,000.00.
- **Cash:** No mandatory cash floor—the AI can stay fully invested or hold cash whenever it chooses. Current cash: **$0.00 (0.0%)**.
- **1 Batch Per Day Cap:** At most one batch of trades per calendar day. Most days, doing nothing is fine—every research run still writes an entry to `data/jed_log.jsonl`.
- **Report Card:** Unlocks on Day 30 (currently Day 8).

## 2. The Pipeline (Karpathy Autoresearch)
`$100k + $2,000/month` → `Russell 1000 Price Features (locked prepare.py)` → `Karpathy Autoresearch (train.py → data/model.pt)` → `model.pt Target Weights + Fundamentals + Qwen Veto` → `Score vs. SPY`

Read-only `prepare.py` downloads 5 years of Russell 1000 + core ETF prices and builds 16 strictly causal features (zero lookahead). Overnight, the Karpathy `autoresearch` loop (`program.md`) proposes single-hypothesis edits to `train.py`, trains `StockAlphaNet` under a fixed time budget, and evaluates out-of-sample excess return vs. `SPY`—promoting new weights to `data/model.pt` only when `val_score` improves, and reverting everything else. All experiments are logged in `data/results.tsv` and `data/research_notes.jsonl`.

### Overnight Experiment Summary (`2026-12-31`)
- **Experiments Run:** 48 (435 all-time, 32 kept all-time)
- **Incumbent Weight Updates:** **3 kept — updated `train.py` & promoted new weights to `data/model.pt`**
- **Rejected:** 22 discarded · 23 timeouts/errors
- **OOS Val Score:** `+1.2138 → +2.8524` (`+0.90%` excess vs. SPY · `69.6%` beat-SPY rate)

#### Experiments That Updated Incumbent Weights
| Exp | Variant | Hypothesis | Val Score | Excess vs. SPY | Beat SPY |
|---:|---|---|---|---:|---:|
| #2 | `StockAlphaNet+LayerBoost` | Increase n_layers from 4 to 5 to enhance the model's capacity to capture complex patterns while maintaining parameter efficiency through careful scaling. | `+1.2138 → +2.6214` | +1.10% | 65.2% |
| #5 | `StockAlphaNet+WarmupBoost` | Decrease warmup_ratio from 0.2 to 0.15 to accelerate learning rate ramp-up, enabling faster convergence and better utilization of the time budget while maintaining parameter efficiency. | `+2.6214 → +2.8211` | +0.86% | 69.6% |
| #20 | `StockAlphaNet+LRWarmup` | Increase warmup_ratio from 0.15 to 0.2 to extend the initial learning rate ramp-up period, allowing more stable gradient updates during early training phases while maintaining computational efficiency through minimal parameter changes. | `+2.8211 → +2.8524` | +0.90% | 69.6% |

<details>
<summary>Sample discarded experiments from 2026-12-31 (last 5)</summary>

- **Exp #47 · `StockAlphaNet+RankBoost`** (score `+1.9719`): Increase rank_loss_weight from 2.0 to 3.0 to prioritize rank correlation over Huber loss, potentially improving the model's ability to capture relative performance in the validation split.
- **Exp #45 · `StockAlphaNet+DeepRes`** (score `+0.5615`): Increase the number of residual blocks (n_layers) from 5 to 8 to enhance the model's capacity to capture complex patterns in the Russell 1000 data, potentially improving the rank correlation loss and excess returns.
- **Exp #41 · `StockAlphaNet+Softcap1.5`** (score `+1.2260`): Increase the softcap from 1.0 to 1.5 to expand the prediction range, allowing the model to capture higher excess returns without saturation while maintaining stability.
- **Exp #39 · `StockAlphaNet+GELU`** (score `+1.1587`): Replace ReLU^2 with GELU in residual blocks to improve non-linear expressiveness while maintaining computational efficiency.
- **Exp #38 · `StockAlphaNet+RankBoost`** (score `+2.6427`): Increase rank_loss_weight from 2.0 to 3.0 to prioritize rank correlation over Huber loss, potentially improving excess returns while maintaining robustness to outliers.

</details>

## 3. Model Signal vs. Jed's Portfolio (Decision Audit)
Before Jed decides whether to trade, `run_daily.py` runs inference with the active `data/model.pt` checkpoint across the Russell 1000 to compute target portfolio weights, fetches dated fundamentals & SEC filings for those picks plus current holdings, and hands both to `ollama:qwen3:8b`—which keeps final veto power to adopt, trim, or hold steady.

- **Active Checkpoint:** `data/model.pt` (`315f3c6dc1a4`) · **OOS Val Score:** `2.8524`
- **Today's Decision Path:** Qwen LLM (veto-enabled)

| Ticker | `model.pt` Target | Jed Actual | Delta | Status |
|---|---:|---:|---:|---|
| **SPY** | 25.0% | 15.5% | -9.5% | Underweight vs. model |
| **RH** | 3.2% | 0.0% | -3.2% | Vetoed / not bought |
| **TSLA** | 2.1% | 0.0% | -2.1% | Vetoed / not bought |
| **SNDK** | 0.0% | 21.5% | +21.5% | Held (outside today's top-K) |
| **GPK** | 0.0% | 10.4% | +10.4% | Held (outside today's top-K) |
| **MRVL** | 0.0% | 9.8% | +9.8% | Held (outside today's top-K) |
| **AVAV** | 0.0% | 9.0% | +9.0% | Held (outside today's top-K) |
| **COIN** | 0.0% | 8.3% | +8.3% | Held (outside today's top-K) |
| **VICR** | 0.0% | 7.9% | +7.9% | Held (outside today's top-K) |
| **SMTC** | 0.0% | 7.7% | +7.7% | Held (outside today's top-K) |
| **TER** | 0.0% | 7.6% | +7.6% | Held (outside today's top-K) |
| **AMKR** | 0.0% | 2.3% | +2.3% | Held (outside today's top-K) |

## 4. Jed's Research Log (Every Run, Trade or Hold)
- `2026-12-31` (Day 8) **Today: Jed did nothing.** *"No cash, no moves—market's got the day off."* — Discarded autoresearch findings and model weights due to timeout errors and conflicting config changes. No cash available to rebalance; holding steady aligns with long-term value discipline.
- `2026-12-30` (Day 7) **Today: Jed did nothing.** *"Market's got the lead, I'm stuck with the wrench—no cash to chase."* — Reviewed 10 tickers on 2026-12-30 (top 3Y model upside is COIN (+39.6% to $130.29 from $93.30)). Held steady with $0.00 in cash.
- `2026-12-29` (Day 6) **Today: Jed did nothing.** *"Left the wrench in the bag, let the market take the lead."* — Autoresearch errors invalidated the model's target weights; SPY's 25% allocation is not adopted. Focus remains on watchlist opportunities with >20% 3Y upside, but zero available cash limits action.
- `2026-12-28` (Day 5) **Today: Jed did nothing.** *"No cash, no moves—wrench in the bag today."* — Reviewed model's SPY 25% target weight and watchlist 3Y targets. No trades executed due to zero available cash; portfolio rebalancing requires selling existing positions, which is not justified without new capital.
- `2026-12-27` (Day 4) **Today: bought AMKR.** *"Gonna need a bigger wrench to catch up to SPY—AMKR’s my last hope."* — Rebalanced toward AMKR (37.3% 3Y upside) and COIN (36.3% 3Y upside) despite model weights, as autoresearch adjustments suggest model instability. Prioritized highest-margin opportunities with $2240.
- `2026-12-26` (Day 3) **Today: Jed did nothing.** *"Left the wrench in the bag, SPY's got the lead."* — Reviewed model weights and watchlist 3Y targets; discarded model weights due to recent autoresearch errors. Prioritized high-upside watchlist stocks but available cash ($2240) insufficient to meaningfully impact portfolio without overcommitting.
- `2026-12-25` (Day 2) **Today: Jed did nothing.** *"Cash in the coffer, no moves today."* — Reviewed 16 tickers on 2026-12-25 (top 3Y model upside is KTOS (+39.6% to $46.90 from $33.60)). Held steady with $2,240.00 in cash.
- `2026-12-24` (Day 1) **Today: bought SNDK, SPY, GPK, MRVL, AVAV, COIN, VICR, SMTC, TER.** *"Bought a bunch, left enough for my next pipe fix."* — Reviewed 9 tickers on 2026-12-24 (top 3Y model upside is COIN (+36.6% to $138.04 from $101.09)). Executed: BUY SNDK ($22,000), BUY SPY ($15,000), BUY GPK ($9,980), BUY MRVL ($9,670), BUY AVAV ($9,210), BUY COIN ($8,430), BUY VICR ($8,130), BUY SMTC ($7,860), BUY TER ($7,480).

## 5. Full Benchmark Comparison (SPY, QQQ, DIA)
| Account / Benchmark | Value | Return | vs. Jed ($) |
|---|---:|---:|---:|
| **Jed's Portfolio** | **$94,626.13** | **-5.37%** | — |
| SPY (Same Deposits) | $97,930.15 | -2.07% | -$3,304.02 |
| QQQ (Same Deposits) | $97,125.18 | -2.87% | -$2,499.05 |
| DIA (Same Deposits) | $98,309.33 | -1.69% | -$3,683.20 |

## 6. Detailed Holdings Ledger (Exact Shares & Cost Basis)
| Holding | Shares | Avg Cost | Current | Value | P&L |
|---|---:|---:|---:|---:|---:|
| **SNDK** | 242.75 | $90.63 | $83.77 | $20,334.97 | -$1,665.25 (-7.57%) |
| **SPY** | 20.31 | $738.57 | $723.41 | $14,692.01 | -$307.89 (-2.05%) |
| **GPK** | 949.12 | $10.52 | $10.36 | $9,832.89 | -$151.86 (-1.52%) |
| **MRVL** | 59.29 | $163.09 | $155.54 | $9,222.45 | -$447.66 (-4.63%) |
| **AVAV** | 67.23 | $137.00 | $127.37 | $8,562.61 | -$647.39 (-7.03%) |
| **COIN** | 83.39 | $101.09 | $94.46 | $7,877.12 | -$552.88 (-6.56%) |
| **VICR** | 61.39 | $132.44 | $122.43 | $7,515.52 | -$614.48 (-7.56%) |
| **SMTC** | 68.41 | $114.89 | $106.19 | $7,264.80 | -$595.20 (-7.57%) |
| **TER** | 33.33 | $224.39 | $215.25 | $7,175.32 | -$304.68 (-4.07%) |
| **AMKR** | 73.25 | $30.58 | $29.33 | $2,148.44 | -$91.56 (-4.09%) |
| **CASH (USD)** | — | $1.00 | $1.00 | $0.00 (0.0%) | — |
| **TOTAL PORTFOLIO** | — | — | — | **$94,626.13** | **-5.37%** |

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
- **Matured predictions:** 0 · **In-flight predictions:** 320
- Raw receipts: `data/jed_portfolio.json` · `data/jed_log.jsonl` · `data/jed_trades.jsonl` · `data/results.tsv` · `data/research_notes.jsonl` · `data/predictions.jsonl`

> [!WARNING]
> **NOT FINANCIAL ADVICE: Jed is a simulation and an open-source experiment. Do not bet your plumbing money based on a local LLM.**

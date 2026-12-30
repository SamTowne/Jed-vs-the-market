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

### Overnight Experiment Summary (`2026-12-29`)
- **Experiments Run:** 48 (339 all-time, 25 kept all-time)
- **Incumbent Weight Updates:** **1 kept — updated `train.py` & promoted new weights to `data/model.pt`**
- **Rejected:** 8 discarded · 39 timeouts/errors
- **OOS Val Score:** `+1.2141 → +1.9357` (`+0.41%` excess vs. SPY · `65.2%` beat-SPY rate)

#### Experiments That Updated Incumbent Weights
| Exp | Variant | Hypothesis | Val Score | Excess vs. SPY | Beat SPY |
|---:|---|---|---|---:|---:|
| #5 | `StockAlphaNet+RankBoost2` | Increasing the rank_loss_weight from 4.0 to 4.5 further emphasizes ranking accuracy, potentially improving out-of-sample performance while maintaining generalization through balanced loss weighting. | `+1.2141 → +1.9357` | +0.41% | 65.2% |

<details>
<summary>Sample discarded experiments from 2026-12-29 (last 5)</summary>

- **Exp #48 · `StockAlphaNet+RankBoost`** (score `+1.3708`): Increase rank_loss_weight from 4.5 to 6.0 to prioritize ranking accuracy over prediction precision, enhancing out-of-sample excess returns.
- **Exp #40 · `StockAlphaNet+HuberTune`** (score `+1.1228`): Adjust Huber loss's beta parameter to 0.1 for better outlier resilience while maintaining gradient flow, potentially improving out-of-sample ranking.
- **Exp #25 · `StockAlphaNet+HuberTune`** (score `+1.5837`): Increasing the Huber loss's beta parameter to 0.1 improves robustness to noisy return distributions while maintaining gradient flow, potentially boosting out-of-sample ranking without parameter count increase.
- **Exp #14 · `StockAlphaNet+LRDance`** (score `+0.6259`): Adjusting the learning rate warmup and warmdown ratios to 0.3 and 0.2 respectively may improve training dynamics by allowing slower initial learning and sharper cooldown, enhancing convergence and generalization.
- **Exp #11 · `StockAlphaNet+RankBoost3`** (score `+0.9285`): Increasing the rank_loss_weight from 4.5 to 5.0 further emphasizes ranking accuracy, potentially improving out-of-sample performance while maintaining generalization through balanced loss weighting.

</details>

## 3. Model Signal vs. Jed's Portfolio (Decision Audit)
Before Jed decides whether to trade, `run_daily.py` runs inference with the active `data/model.pt` checkpoint across the Russell 1000 to compute target portfolio weights, fetches dated fundamentals & SEC filings for those picks plus current holdings, and hands both to `ollama:qwen3:8b`—which keeps final veto power to adopt, trim, or hold steady.

- **Active Checkpoint:** `data/model.pt` (`0ebda83c7bb3`) · **OOS Val Score:** `1.9357`
- **Today's Decision Path:** Qwen LLM (veto-enabled)

| Ticker | `model.pt` Target | Jed Actual | Delta | Status |
|---|---:|---:|---:|---|
| **SPY** | 25.0% | 15.5% | -9.5% | Underweight vs. model |
| **SNDK** | 0.0% | 21.7% | +21.7% | Held (outside today's top-K) |
| **GPK** | 0.0% | 10.4% | +10.4% | Held (outside today's top-K) |
| **MRVL** | 0.0% | 9.8% | +9.8% | Held (outside today's top-K) |
| **AVAV** | 0.0% | 8.9% | +8.9% | Held (outside today's top-K) |
| **COIN** | 0.0% | 8.3% | +8.3% | Held (outside today's top-K) |
| **VICR** | 0.0% | 8.0% | +8.0% | Held (outside today's top-K) |
| **TER** | 0.0% | 7.6% | +7.6% | Held (outside today's top-K) |
| **SMTC** | 0.0% | 7.6% | +7.6% | Held (outside today's top-K) |
| **AMKR** | 0.0% | 2.3% | +2.3% | Held (outside today's top-K) |

## 4. Jed's Research Log (Every Run, Trade or Hold)
- `2026-12-29` (Day 6) **Today: Jed did nothing.** *"Left the wrench in the bag, let the market take the lead."* — Autoresearch errors invalidated the model's target weights; SPY's 25% allocation is not adopted. Focus remains on watchlist opportunities with >20% 3Y upside, but zero available cash limits action.
- `2026-12-28` (Day 5) **Today: Jed did nothing.** *"No cash, no moves—wrench in the bag today."* — Reviewed model's SPY 25% target weight and watchlist 3Y targets. No trades executed due to zero available cash; portfolio rebalancing requires selling existing positions, which is not justified without new capital.
- `2026-12-27` (Day 4) **Today: bought AMKR.** *"Gonna need a bigger wrench to catch up to SPY—AMKR’s my last hope."* — Rebalanced toward AMKR (37.3% 3Y upside) and COIN (36.3% 3Y upside) despite model weights, as autoresearch adjustments suggest model instability. Prioritized highest-margin opportunities with $2240.
- `2026-12-26` (Day 3) **Today: Jed did nothing.** *"Left the wrench in the bag, SPY's got the lead."* — Reviewed model weights and watchlist 3Y targets; discarded model weights due to recent autoresearch errors. Prioritized high-upside watchlist stocks but available cash ($2240) insufficient to meaningfully impact portfolio without overcommitting.
- `2026-12-25` (Day 2) **Today: Jed did nothing.** *"Cash in the coffer, no moves today."* — Reviewed 16 tickers on 2026-12-25 (top 3Y model upside is KTOS (+39.6% to $46.90 from $33.60)). Held steady with $2,240.00 in cash.
- `2026-12-24` (Day 1) **Today: bought SNDK, SPY, GPK, MRVL, AVAV, COIN, VICR, SMTC, TER.** *"Bought a bunch, left enough for my next pipe fix."* — Reviewed 9 tickers on 2026-12-24 (top 3Y model upside is COIN (+36.6% to $138.04 from $101.09)). Executed: BUY SNDK ($22,000), BUY SPY ($15,000), BUY GPK ($9,980), BUY MRVL ($9,670), BUY AVAV ($9,210), BUY COIN ($8,430), BUY VICR ($8,130), BUY SMTC ($7,860), BUY TER ($7,480).

## 5. Full Benchmark Comparison (SPY, QQQ, DIA)
| Account / Benchmark | Value | Return | vs. Jed ($) |
|---|---:|---:|---:|
| **Jed's Portfolio** | **$96,698.01** | **-3.30%** | — |
| SPY (Same Deposits) | $99,671.04 | -0.33% | -$2,973.03 |
| QQQ (Same Deposits) | $98,913.70 | -1.09% | -$2,215.69 |
| DIA (Same Deposits) | $100,206.86 | +0.21% | -$3,508.85 |

## 6. Detailed Holdings Ledger (Exact Shares & Cost Basis)
| Holding | Shares | Avg Cost | Current | Value | P&L |
|---|---:|---:|---:|---:|---:|
| **SNDK** | 242.75 | $90.63 | $86.52 | $21,002.53 | -$997.69 (-4.53%) |
| **SPY** | 20.31 | $738.57 | $736.27 | $14,953.19 | -$46.71 (-0.31%) |
| **GPK** | 949.12 | $10.52 | $10.55 | $10,013.22 | +$28.47 (+0.29%) |
| **MRVL** | 59.29 | $163.09 | $159.62 | $9,464.37 | -$205.74 (-2.13%) |
| **AVAV** | 67.23 | $137.00 | $128.23 | $8,620.43 | -$589.57 (-6.40%) |
| **COIN** | 83.39 | $101.09 | $96.40 | $8,038.90 | -$391.10 (-4.64%) |
| **VICR** | 61.39 | $132.44 | $125.81 | $7,723.01 | -$406.99 (-5.01%) |
| **SMTC** | 68.41 | $114.89 | $107.05 | $7,323.64 | -$536.36 (-6.82%) |
| **TER** | 33.33 | $224.39 | $220.31 | $7,343.99 | -$136.01 (-1.82%) |
| **AMKR** | 73.25 | $30.58 | $30.23 | $2,214.73 | -$25.27 (-1.13%) |
| **CASH (USD)** | — | $1.00 | $1.00 | $0.00 (0.0%) | — |
| **TOTAL PORTFOLIO** | — | — | — | **$96,698.01** | **-3.30%** |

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
- **Matured predictions:** 0 · **In-flight predictions:** 232
- Raw receipts: `data/jed_portfolio.json` · `data/jed_log.jsonl` · `data/jed_trades.jsonl` · `data/results.tsv` · `data/research_notes.jsonl` · `data/predictions.jsonl`

> [!WARNING]
> **NOT FINANCIAL ADVICE: Jed is a simulation and an open-source experiment. Do not bet your plumbing money based on a local LLM.**

# How Jed vs. The Market Works

[← Back to Scoreboard](README.md) · [Live Dashboard](https://samtowne.github.io/Jed-vs-the-market/) · **Model:** `ollama:qwen3:8b` · **Updated:** `2027-01-01`

## 1. The Rules (Plumber Cashflow & Guardrails)
- **Starting Stake:** $100,000 inheritance on Day 1.
- **Monthly Contribution:** $2,000.00/month deposited on the 1st of each month into Jed and each shadow index.
- **Total Contributed Since 2026-12-24:** $102,000.00.
- **Cash:** No mandatory cash floor—the AI can stay fully invested or hold cash whenever it chooses. Current cash: **$58.00 (0.1%)**.
- **1 Batch Per Day Cap:** At most one batch of trades per calendar day. Most days, doing nothing is fine—every research run still writes an entry to `data/jed_log.jsonl`.
- **Report Card:** Unlocks on Day 30 (currently Day 9).

## 2. The Pipeline (Karpathy Autoresearch)
`$100k + $2,000/month` → `Russell 1000 Price Features (locked prepare.py)` → `Karpathy Autoresearch (train.py → data/model.pt)` → `model.pt Target Weights + Fundamentals + Qwen Veto` → `Score vs. SPY`

Read-only `prepare.py` downloads 5 years of Russell 1000 + core ETF prices and builds 16 strictly causal features (zero lookahead). Overnight, the Karpathy `autoresearch` loop (`program.md`) proposes single-hypothesis edits to `train.py`, trains `StockAlphaNet` under a fixed time budget, and evaluates out-of-sample excess return vs. `SPY`—promoting new weights to `data/model.pt` only when `val_score` improves, and reverting everything else. All experiments are logged in `data/results.tsv` and `data/research_notes.jsonl`.

### Overnight Experiment Summary (`2027-01-01`)
- **Experiments Run:** 48 (483 all-time, 36 kept all-time)
- **Incumbent Weight Updates:** **4 kept — updated `train.py` & promoted new weights to `data/model.pt`**
- **Rejected:** 13 discarded · 31 timeouts/errors
- **OOS Val Score:** `+0.6595 → +2.2239` (`+0.70%` excess vs. SPY · `65.2%` beat-SPY rate)

#### Experiments That Updated Incumbent Weights
| Exp | Variant | Hypothesis | Val Score | Excess vs. SPY | Beat SPY |
|---:|---|---|---|---:|---:|
| #8 | `StockAlphaNet+RankFocus` | Increase rank_loss_weight from 2.0 to 3.0 to prioritize rank correlation over mean squared error, enhancing the model's ability to capture relative returns. | `+0.6595 → +1.1967` | +0.55% | 56.5% |
| #10 | `StockAlphaNet+Diversify` | Increase top_k from 128 to 256 to consider more stocks in portfolio mapping, improving diversification and rank correlation signals. | `+1.1967 → +1.9921` | +0.47% | 65.2% |
| #13 | `StockAlphaNet+RankFocus` | Increase rank_loss_weight from 3.0 to 4.0 to further prioritize rank correlation over mean squared error, enhancing the model's ability to capture relative returns. | `+1.9921 → +2.0872` | +0.56% | 65.2% |
| #22 | `StockAlphaNet+StrongerReg` | Increase weight_decay from 1e-2 to 1e-1 to enhance regularization and improve generalization, which may elevate val_score through better parameter stability and reduced overfitting. | `+2.0872 → +2.2239` | +0.70% | 65.2% |

<details>
<summary>Sample discarded experiments from 2027-01-01 (last 5)</summary>

- **Exp #48 · `StockAlphaNet+LRAdjust`** (score `+1.8013`): Adjust warmup and warmdown ratios to 0.3 and 0.2 respectively, allowing more time for initial learning rate ramp-up and reducing cooldown phase to maintain higher effective learning rates during training.
- **Exp #47 · `StockAlphaNet+RankBoost`** (score `+1.4967`): Increase `rank_loss_weight` to 8.0 to prioritize rank correlation learning, which directly targets the excess return objective with minimal code change.
- **Exp #43 · `StockAlphaNet+OptBetas`** (score `+1.6828`): Adjust AdamW betas to (0.9, 0.999) for improved training stability and rank correlation learning.
- **Exp #41 · `StockAlphaNet+SiLU`** (score `+1.8071`): Replace ReLU^2 with SiLU (Swish) in residual blocks to enhance non-linear expressiveness and improve training dynamics for rank correlation.
- **Exp #39 · `StockAlphaNet+DiversifiedTopK`** (score `+1.5944`): Increase `top_k` to 512 to include more stocks in the portfolio, improving diversification and capturing more of the market's movement while maintaining risk control.

</details>

## 3. Model Signal vs. Jed's Portfolio (Decision Audit)
Before Jed decides whether to trade, `run_daily.py` runs inference with the active `data/model.pt` checkpoint across the Russell 1000 to compute target portfolio weights, fetches dated fundamentals & SEC filings for those picks plus current holdings, and hands both to `ollama:qwen3:8b`—which keeps final veto power to adopt, trim, or hold steady.

- **Active Checkpoint:** `data/model.pt` (`37f3e91c4289`) · **OOS Val Score:** `2.2239`
- **Today's Decision Path:** Qwen LLM (veto-enabled)

| Ticker | `model.pt` Target | Jed Actual | Delta | Status |
|---|---:|---:|---:|---|
| **SPY** | 25.0% | 15.2% | -9.8% | Underweight vs. model |
| **DOCN** | 2.2% | 2.0% | -0.2% | Aligned with model |
| **SNDK** | 0.0% | 21.1% | +21.1% | Held (outside today's top-K) |
| **GPK** | 0.0% | 10.2% | +10.2% | Held (outside today's top-K) |
| **MRVL** | 0.0% | 9.5% | +9.5% | Held (outside today's top-K) |
| **AVAV** | 0.0% | 8.9% | +8.9% | Held (outside today's top-K) |
| **COIN** | 0.0% | 8.2% | +8.2% | Held (outside today's top-K) |
| **VICR** | 0.0% | 7.8% | +7.8% | Held (outside today's top-K) |
| **SMTC** | 0.0% | 7.5% | +7.5% | Held (outside today's top-K) |
| **TER** | 0.0% | 7.4% | +7.4% | Held (outside today's top-K) |
| **AMKR** | 0.0% | 2.2% | +2.2% | Held (outside today's top-K) |
| **CASH** | 0.0% | 0.1% | +0.1% | Optional cash |

## 4. Jed's Research Log (Every Run, Trade or Hold)
- `2027-01-01` (Day 9) **Today: bought DOCN.** *"DOCN's the fix, even if it's a small chunk."* — Reviewed model's target weights for DOCN (2.18%) and SPY (25%). DOCN's 27.5% 3Y upside with $88M FCF margin of safety aligns with the model's focus on AI infrastructure growth, while SPY's 19.1% 3Y target reflects broad market optimism.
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
| **Jed's Portfolio** | **$96,626.13** | **-5.27%** | — |
| SPY (Same Deposits) | $99,930.15 | -2.03% | -$3,304.02 |
| QQQ (Same Deposits) | $99,125.18 | -2.82% | -$2,499.05 |
| DIA (Same Deposits) | $100,309.33 | -1.66% | -$3,683.20 |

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
| **DOCN** | 25.00 | $77.68 | $77.68 | $1,942.00 | +$0.00 (+0.00%) |
| **CASH (USD)** | — | $1.00 | $1.00 | $58.00 (0.1%) | — |
| **TOTAL PORTFOLIO** | — | — | — | **$96,626.13** | **-5.27%** |

## 7. Recent Trade History (Last 15 Trades)
- `2027-01-01` **BUY DOCN**: 25.0000 shares @ $77.68 ($1,942.00) [`ollama:qwen3:8b`] — *DOCN's 27.5% 3Y upside to $99.07 with $88M FCF cushion matches the model's AI infrastructure focus, and the $77.68 price offers 27.5% margin of safety against 2029 target.*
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
- **Matured predictions:** 0 · **In-flight predictions:** 356
- Raw receipts: `data/jed_portfolio.json` · `data/jed_log.jsonl` · `data/jed_trades.jsonl` · `data/results.tsv` · `data/research_notes.jsonl` · `data/predictions.jsonl`

> [!WARNING]
> **NOT FINANCIAL ADVICE: Jed is a simulation and an open-source experiment. Do not bet your plumbing money based on a local LLM.**

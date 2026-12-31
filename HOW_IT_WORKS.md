# How Jed vs. The Market Works

[← Back to Scoreboard](README.md) · [Live Dashboard](https://samtowne.github.io/Jed-vs-the-market/) · **Model:** `ollama:qwen3:8b` · **Updated:** `2026-12-30`

## 1. The Rules (Plumber Cashflow & Guardrails)
- **Starting Stake:** $100,000 inheritance on Day 1.
- **Monthly Contribution:** $2,000.00/month deposited on the 1st of each month into Jed and each shadow index.
- **Total Contributed Since 2026-12-24:** $100,000.00.
- **Cash:** No mandatory cash floor—the AI can stay fully invested or hold cash whenever it chooses. Current cash: **$0.00 (0.0%)**.
- **1 Batch Per Day Cap:** At most one batch of trades per calendar day. Most days, doing nothing is fine—every research run still writes an entry to `data/jed_log.jsonl`.
- **Report Card:** Unlocks on Day 30 (currently Day 7).

## 2. The Pipeline (Karpathy Autoresearch)
`$100k + $2,000/month` → `Russell 1000 Price Features (locked prepare.py)` → `Karpathy Autoresearch (train.py → data/model.pt)` → `model.pt Target Weights + Fundamentals + Qwen Veto` → `Score vs. SPY`

Read-only `prepare.py` downloads 5 years of Russell 1000 + core ETF prices and builds 16 strictly causal features (zero lookahead). Overnight, the Karpathy `autoresearch` loop (`program.md`) proposes single-hypothesis edits to `train.py`, trains `StockAlphaNet` under a fixed time budget, and evaluates out-of-sample excess return vs. `SPY`—promoting new weights to `data/model.pt` only when `val_score` improves, and reverting everything else. All experiments are logged in `data/results.tsv` and `data/research_notes.jsonl`.

### Overnight Experiment Summary (`2026-12-30`)
- **Experiments Run:** 48 (387 all-time, 29 kept all-time)
- **Incumbent Weight Updates:** **4 kept — updated `train.py` & promoted new weights to `data/model.pt`**
- **Rejected:** 12 discarded · 32 timeouts/errors
- **OOS Val Score:** `+1.4819 → +2.2787` (`+0.76%` excess vs. SPY · `65.2%` beat-SPY rate)

#### Experiments That Updated Incumbent Weights
| Exp | Variant | Hypothesis | Val Score | Excess vs. SPY | Beat SPY |
|---:|---|---|---|---:|---:|
| #10 | `StockAlphaNet+HuberTune` | Adjust Huber loss's beta parameter from 0.05 to 0.1 to enhance robustness to noisy return distributions while maintaining predictive signal. | `+1.4819 → +1.6350` | +0.55% | 60.9% |
| #21 | `StockAlphaNet+HuberTune` | Adjust Huber loss's beta parameter from 0.1 to 0.15 to enhance robustness to noisy return distributions while maintaining predictive signal, improving out-of-sample ranking and val_score. | `+1.6350 → +2.0745` | +0.55% | 65.2% |
| #23 | `StockAlphaNet+RankTune` | Reduce rank_loss_weight from 4.5 to 2.0 to balance Huber loss dominance and rank correlation signal, improving generalization and val_score. | `+2.0745 → +2.0949` | +0.57% | 65.2% |
| #45 | `StockAlphaNet+MLPBoost` | Increase mlp_mult from 2 to 4 to boost the model's capacity to capture complex feature interactions without increasing parameter count excessively, potentially improving val_score with minimal code change (1 LOC). | `+2.0949 → +2.2787` | +0.76% | 65.2% |

<details>
<summary>Sample discarded experiments from 2026-12-30 (last 5)</summary>

- **Exp #48 · `StockAlphaNet+SoftcapBoost`** (score `+0.5097`): Increase softcap from 1.0 to 1.5 to allow the model to capture a wider range of predicted returns before applying the tanh, potentially improving val_score through enhanced signal amplification.
- **Exp #46 · `StockAlphaNet+MLPBoost2`** (score `+0.0468`): Increase mlp_mult from 4 to 8 to further boost feature interaction capacity while maintaining parameter efficiency, building on the prior MLPBoost success.
- **Exp #44 · `StockAlphaNet+RegBoost`** (score `+0.3525`): Increase weight_decay from 1e-2 to 1e-1 to enhance regularization, reducing overfitting and improving generalization on the validation set.
- **Exp #42 · `StockAlphaNet+RankTune`** (score `-0.0299`): Reduce rank_loss_weight from 2.0 to 1.0 to balance Huber loss dominance, allowing the model to prioritize return prediction over ranking signals while maintaining robustness to noise.
- **Exp #41 · `StockAlphaNet+DepthBoost`** (score `+0.1069`): Increase n_layers from 4 to 6 to enhance model depth for complex pattern recognition while maintaining parameter efficiency through residual connections.

</details>

## 3. Model Signal vs. Jed's Portfolio (Decision Audit)
Before Jed decides whether to trade, `run_daily.py` runs inference with the active `data/model.pt` checkpoint across the Russell 1000 to compute target portfolio weights, fetches dated fundamentals & SEC filings for those picks plus current holdings, and hands both to `ollama:qwen3:8b`—which keeps final veto power to adopt, trim, or hold steady.

- **Active Checkpoint:** `data/model.pt` (`c6f77303e774`) · **OOS Val Score:** `2.2787`
- **Today's Decision Path:** Deterministic fallback (held steady) (TimeoutError: timed out)

| Ticker | `model.pt` Target | Jed Actual | Delta | Status |
|---|---:|---:|---:|---|
| **SPY** | 25.0% | 15.5% | -9.5% | Underweight vs. model |
| **SNDK** | 0.0% | 21.7% | +21.7% | Held (outside today's top-K) |
| **GPK** | 0.0% | 10.5% | +10.5% | Held (outside today's top-K) |
| **MRVL** | 0.0% | 9.8% | +9.8% | Held (outside today's top-K) |
| **AVAV** | 0.0% | 9.0% | +9.0% | Held (outside today's top-K) |
| **COIN** | 0.0% | 8.1% | +8.1% | Held (outside today's top-K) |
| **VICR** | 0.0% | 7.9% | +7.9% | Held (outside today's top-K) |
| **SMTC** | 0.0% | 7.6% | +7.6% | Held (outside today's top-K) |
| **TER** | 0.0% | 7.6% | +7.6% | Held (outside today's top-K) |
| **AMKR** | 0.0% | 2.3% | +2.3% | Held (outside today's top-K) |

## 4. Jed's Research Log (Every Run, Trade or Hold)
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
| **Jed's Portfolio** | **$95,699.23** | **-4.30%** | — |
| SPY (Same Deposits) | $98,769.46 | -1.23% | -$3,070.23 |
| QQQ (Same Deposits) | $98,167.50 | -1.83% | -$2,468.27 |
| DIA (Same Deposits) | $99,212.35 | -0.79% | -$3,513.12 |

## 6. Detailed Holdings Ledger (Exact Shares & Cost Basis)
| Holding | Shares | Avg Cost | Current | Value | P&L |
|---|---:|---:|---:|---:|---:|
| **SNDK** | 242.75 | $90.63 | $85.55 | $20,767.06 | -$1,233.16 (-5.61%) |
| **SPY** | 20.31 | $738.57 | $729.61 | $14,817.93 | -$181.97 (-1.21%) |
| **GPK** | 949.12 | $10.52 | $10.56 | $10,022.71 | +$37.96 (+0.38%) |
| **MRVL** | 59.29 | $163.09 | $157.96 | $9,365.94 | -$304.17 (-3.15%) |
| **AVAV** | 67.23 | $137.00 | $128.67 | $8,650.01 | -$559.99 (-6.08%) |
| **COIN** | 83.39 | $101.09 | $93.30 | $7,780.38 | -$649.62 (-7.71%) |
| **VICR** | 61.39 | $132.44 | $123.23 | $7,564.63 | -$565.37 (-6.95%) |
| **SMTC** | 68.41 | $114.89 | $106.79 | $7,305.85 | -$554.15 (-7.05%) |
| **TER** | 33.33 | $224.39 | $217.18 | $7,239.66 | -$240.34 (-3.21%) |
| **AMKR** | 73.25 | $30.58 | $29.83 | $2,185.06 | -$54.94 (-2.45%) |
| **CASH (USD)** | — | $1.00 | $1.00 | $0.00 (0.0%) | — |
| **TOTAL PORTFOLIO** | — | — | — | **$95,699.23** | **-4.30%** |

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
- **Matured predictions:** 0 · **In-flight predictions:** 272
- Raw receipts: `data/jed_portfolio.json` · `data/jed_log.jsonl` · `data/jed_trades.jsonl` · `data/results.tsv` · `data/research_notes.jsonl` · `data/predictions.jsonl`

> [!WARNING]
> **NOT FINANCIAL ADVICE: Jed is a simulation and an open-source experiment. Do not bet your plumbing money based on a local LLM.**

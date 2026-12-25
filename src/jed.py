"""Jed's plumber-wage model, $100k inheritance, optional cash management, daily research log, streaks, and benchmarks."""

from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path

import yfinance as yf

from src.autoresearch import validate_reasoning_text
from src.llm import call_llm, extract_json

# Codified financial rules for Jed (mid-level U.S. plumber)
INITIAL_INHERITANCE = 100_000.00   # Uncle's gift on Day 1
MONTHLY_CONTRIBUTION = 2_000.00    # $2,000/month income deposited on the 1st of each month
MAX_TX_BATCHES_PER_DAY = 1         # At most one set of transactions per day
GRADE_MIN_DAYS = 30                # Hold letter grade until Day 30 (early days are noise)
BENCHMARKS = ["SPY", "QQQ", "DIA"]

_JARGON_RE = re.compile(
    r"\b(alpha|ev/ebitda|ebitda|dcf|mae|sharpe|basis points|bps|multiple expansion|mean[- ]reversion)\b",
    re.IGNORECASE,
)

_IDLE_PLUMBER_LINES = [
    "Nothing worth swinging a wrench at today—holding steady.",
    "Pipes are tight and prices aren't cheap enough. Sitting on my hands.",
    "Quiet day on the job. Checked the numbers and stayed put.",
    "No bargains on the shelf today. Good investors know when to wait.",
]


def monthly_deposit_between(last_date: str, current_date: str) -> float:
    """Count $2,000 monthly contributions for each 1st-of-month strictly after last_date up to current_date."""
    d0 = dt.date.fromisoformat(last_date)
    d1 = dt.date.fromisoformat(current_date)
    if d1 <= d0:
        return 0.0
    count = 0
    year, month = d0.year, d0.month
    while True:
        month += 1
        if month > 12:
            month = 1
            year += 1
        first_of_month = dt.date(year, month, 1)
        if first_of_month > d1:
            break
        if first_of_month > d0:
            count += 1
    return round(count * MONTHLY_CONTRIBUTION, 2)


def fetch_spot_price(ticker: str) -> float | None:
    """Fetch the latest market price for any stock or ETF ticker."""
    try:
        t = yf.Ticker(ticker)
        info = t.info or {}
        p = info.get("currentPrice") or info.get("regularMarketPrice")
        if p is None:
            hist = t.history(period="5d")
            if hist is not None and not hist.empty:
                p = float(hist["Close"].iloc[-1])
        return float(p) if p is not None and float(p) > 0 else None
    except Exception:
        return None


def fetch_benchmark_prices(benchmarks: list[str] = BENCHMARKS) -> dict[str, float]:
    """Fetch current prices for SPY, QQQ, DIA."""
    prices = {}
    for sym in benchmarks:
        p = fetch_spot_price(sym)
        if p is not None:
            prices[sym] = p
    return prices


def _llm_reason_for_item(it: dict) -> str:
    a = it.get("analysis", {})
    thesis = str(a.get("long_term_thesis", "")).strip()
    val = str(a.get("valuation", "")).strip()
    return f"{thesis} {val}".strip() or "Selected by active train.py autoresearch strategy."


def _validated_trade_reason(
    reason: str,
    item: dict | None,
    as_of_date: str,
    price: float,
) -> str:
    """Reject stale or mathematically contradictory trade rationales and fall back to clean thesis text."""
    upsides: dict[str, float] = {}
    if item and price > 0:
        preds = item.get("analysis", {}).get("predictions", {})
        for h, pdata in preds.items():
            if isinstance(pdata, dict) and pdata.get("price"):
                upsides[h] = round((float(pdata["price"]) - price) / price * 100.0, 1)
    cleaned = (reason or "").strip()
    if cleaned and not validate_reasoning_text(cleaned, as_of_date, upsides):
        return cleaned
    if item:
        fallback = _llm_reason_for_item(item)
        if not validate_reasoning_text(fallback, as_of_date, upsides):
            return fallback
    t = item["bundle"]["ticker"] if item else "position"
    u3 = upsides.get("3y")
    if u3 is not None:
        return f"As of {as_of_date}, tested 3-year model shows {u3:+.1f}% upside for {t} from ${price:.2f}."
    return f"Portfolio adjustment on {as_of_date}."


def decide_daily_trades(
    state: dict,
    items: list[dict],
    period_deposit: float,
    llm_cfg: dict | None,
    as_of_date: str | None = None,
    benchmark_prices: dict[str, float] | None = None,
    price_lookup=None,
    autoresearch_notes: list[dict] | None = None,
    strategy_weights: dict[str, float] | None = None,
    decision_meta: dict | None = None,
) -> tuple[list[dict], str]:
    """Decide at most one batch of BUY/SELL orders (or hold) and return (orders, research_note)."""
    meta = decision_meta if decision_meta is not None else {}
    as_of = as_of_date or state.get("last_updated") or dt.date.today().isoformat()
    price_map = {
        it["bundle"]["ticker"]: float(it["bundle"]["price"])
        for it in items
        if it["bundle"].get("price") and float(it["bundle"]["price"]) > 0
    }
    for sym, px in (benchmark_prices or {}).items():
        if px and float(px) > 0 and sym not in price_map:
            price_map[sym] = float(px)
    item_by_ticker = {it["bundle"]["ticker"]: it for it in items}
    lookup_fn = price_lookup or fetch_spot_price

    ranked = []
    for it in items:
        t = it["bundle"]["ticker"]
        p = price_map.get(t)
        if not p:
            continue
        target_3y = float(it["analysis"]["predictions"]["3y"]["price"])
        upside_3y = (target_3y - p) / p
        ranked.append((upside_3y, t, p, target_3y, _validated_trade_reason(_llm_reason_for_item(it), it, as_of, p)))
    ranked.sort(reverse=True)

    # LLM has full discretion (veto power): BUY, SELL, adopt model.pt weights, keep cash, or hold ([])
    if llm_cfg:
        candidates = [
            {
                "ticker": t,
                "price": round(px, 2),
                "target_3y": round(t3y, 2),
                "upside_3y_pct": round(up * 100.0, 1),
                "thesis": reason,
            }
            for up, t, px, t3y, reason in ranked
        ]
        ar_brief = [
            {"date": n.get("date"), "status": n.get("status"), "note": n.get("research_note")}
            for n in (autoresearch_notes or [])[-3:]
        ]
        prompt = f"""You are Jed's disciplined long-term value portfolio manager.
As-of Date: {as_of}
Rules:
- Available cash: ${state['cash']:.2f} (includes ${period_deposit:.2f} deposited today).
- You may deploy all available cash, part of it, or hold cash—there is no required cash balance, just never spend more cash than you have.
- You may pick ANY valid U.S. stock or ETF (including SPY) if backed by research findings—you are not restricted to the seed watchlist.
- You may execute AT MOST ONE batch of trades today, OR return {{"trades": []}} to do nothing.
- Most days, doing nothing is totally fine for a long-term investor unless there is a clear bargain or rebalance need.
- You have final veto power over the PyTorch `data/model.pt` target weights below: you may adopt them, partially rebalance toward them, or hold steady if turnover isn't worth it. Mention briefly in `research_note` why you followed or passed on the model's target weights.
- Every trade MUST be backed by research findings and match the exact prices below—no stale years, no contradictions.
- Active `train.py` (`data/model.pt`) Target Weights: {json.dumps(strategy_weights or {})}
- Recent Autoresearch Findings: {json.dumps(ar_brief)}
- Current holdings: {json.dumps(state['holdings'])}
- Watchlist & 3Y baseline targets: {json.dumps(candidates)}

Return ONLY valid JSON:
{{
  "research_note": "<1-2 crisp factual sentences logging what you reviewed today and why you followed or passed on the model weights>",
  "trades": [{{"action": "BUY" or "SELL", "ticker": "<SYMBOL>", "amount": <USD_AMOUNT>, "reason": "<1 crisp factual sentence>"}}]
}}"""
        try:
            parsed = extract_json(call_llm(prompt, llm_cfg))
            raw_trades = parsed.get("trades")
            raw_note = str(parsed.get("research_note", "")).strip()
            if raw_note and validate_reasoning_text(raw_note, as_of):
                raw_note = ""
            if isinstance(raw_trades, list):
                orders = []
                for tr in raw_trades:
                    act = str(tr.get("action", "")).upper()
                    t = str(tr.get("ticker", "")).upper().strip()
                    amt = float(tr.get("amount", 0))
                    if act not in {"BUY", "SELL"} or not t or amt <= 0:
                        continue
                    px = price_map.get(t)
                    if px is None and t:
                        px = lookup_fn(t)
                        if px and px > 0:
                            price_map[t] = float(px)
                    if px and px > 0:
                        it = item_by_ticker.get(t)
                        t3y = float(it["analysis"]["predictions"]["3y"]["price"]) if it else px
                        upside_pct = round((t3y - px) / px * 100.0, 2) if px > 0 else 0.0
                        orders.append({
                            "action": act,
                            "ticker": t,
                            "amount": round(amt, 2),
                            "price": px,
                            "upside_3y_pct": upside_pct,
                            "reason": _validated_trade_reason(str(tr.get("reason", "")), it, as_of, px),
                        })
                meta["decision_source"] = "llm"
                meta["llm_error"] = ""
                note = raw_note or _default_research_note(as_of, ranked, orders, state["cash"])
                return orders, note
            meta["llm_error"] = "LLM JSON missing valid 'trades' list"
        except Exception as exc:
            meta["llm_error"] = f"{type(exc).__name__}: {exc}"

    # Deterministic fallback (only when llm_cfg is None or LLM errors): follow train.py target_weights if provided
    if strategy_weights and not state["holdings"]:
        budget = round(state["cash"], 2)
        orders = []
        for t, w in sorted(strategy_weights.items(), key=lambda kv: kv[1], reverse=True):
            px = price_map.get(t) or lookup_fn(t)
            amt = round(budget * float(w), 2)
            if px and px > 0 and amt >= 1.0:
                orders.append({
                    "action": "BUY",
                    "ticker": t,
                    "amount": amt,
                    "price": float(px),
                    "upside_3y_pct": 0.0,
                    "reason": f"Allocated {w * 100:.1f}% per active train.py autoresearch strategy.",
                })
        if orders:
            meta["decision_source"] = "fallback_strategy_weights"
            return orders, _default_research_note(as_of, ranked, orders, state["cash"])

    if not state["holdings"]:
        targets = ranked[:3]
        budget = round(state["cash"], 2)
        if not targets or budget < 1.0:
            meta["decision_source"] = "fallback_hold"
            return [], _default_research_note(as_of, ranked, [], state["cash"])
        per_pick = budget / len(targets)
        orders = [
            {
                "action": "BUY",
                "ticker": t,
                "amount": round(per_pick, 2),
                "price": px,
                "upside_3y_pct": round(upside * 100.0, 2),
                "reason": reason,
            }
            for upside, t, px, _, reason in targets
        ]
        meta["decision_source"] = "fallback_top3"
        return orders, _default_research_note(as_of, ranked, orders, state["cash"])

    spend = min(round(period_deposit, 2), round(state["cash"], 2))
    if spend >= 1.0 and ranked:
        upside, t, px, _, reason = ranked[0]
        orders = [{
            "action": "BUY",
            "ticker": t,
            "amount": spend,
            "price": px,
            "upside_3y_pct": round(upside * 100.0, 2),
            "reason": reason,
        }]
        meta["decision_source"] = "fallback_deposit"
        return orders, _default_research_note(as_of, ranked, orders, state["cash"])

    meta["decision_source"] = "fallback_hold"
    return [], _default_research_note(as_of, ranked, [], state["cash"])


def _default_research_note(
    as_of: str,
    ranked: list[tuple],
    orders: list[dict],
    cash: float,
) -> str:
    if not ranked:
        return f"Reviewed watchlist on {as_of}; no actionable pricing data."
    top_up, top_t, top_px, top_3y, _ = ranked[0]
    top_str = f"top 3Y model upside is {top_t} ({top_up * 100.0:+.1f}% to ${top_3y:.2f} from ${top_px:.2f})"
    if not orders:
        return f"Reviewed {len(ranked)} tickers on {as_of} ({top_str}). Held steady with ${cash:,.2f} in cash."
    actions = ", ".join(f"{o['action']} {o['ticker']} (${o['amount']:,.0f})" for o in orders)
    return f"Reviewed {len(ranked)} tickers on {as_of} ({top_str}). Executed: {actions}."


def format_today_summary(today_trades: list[dict]) -> str:
    """Return a concise one-line summary of what Jed did today."""
    if not today_trades:
        return "Today: Jed did nothing."
    buys = [tr["ticker"] for tr in today_trades if tr.get("action") == "BUY"]
    sells = [tr["ticker"] for tr in today_trades if tr.get("action") == "SELL"]
    parts = []
    if buys:
        parts.append(f"bought {', '.join(dict.fromkeys(buys))}")
    if sells:
        parts.append(f"sold {', '.join(dict.fromkeys(sells))}")
    return f"Today: {'; '.join(parts)}."


def _fallback_jed_line(today_trades: list[dict], day_number: int) -> str:
    if not today_trades:
        return _IDLE_PLUMBER_LINES[(day_number - 1) % len(_IDLE_PLUMBER_LINES)]
    buys = list(dict.fromkeys(tr["ticker"] for tr in today_trades if tr.get("action") == "BUY"))
    sells = list(dict.fromkeys(tr["ticker"] for tr in today_trades if tr.get("action") == "SELL"))
    if day_number == 1 and len(buys) >= 2:
        return f"Put Uncle's money to work in {', '.join(buys)}—good bones and fair prices."
    if buys and sells:
        return f"Swapped out some {', '.join(sells)} for {', '.join(buys)}. Gotta replace the leaky joints."
    if buys:
        if len(buys) == 1:
            return f"Cheap enough for me—picked up some {buys[0]}."
        return f"Found a couple fair deals in {', '.join(buys)}."
    return f"Trimmed {', '.join(sells)} to tighten up the pipes."


def generate_jed_daily_line(
    today_trades: list[dict],
    day_number: int,
    spy_diff_dollars: float,
    streak_label: str,
    cash: float,
    as_of_date: str,
    llm_cfg: dict | None = None,
) -> str:
    """Generate one short first-person plumber-talk line for Jed's scoreboard."""
    fallback = _fallback_jed_line(today_trades, day_number)
    if not llm_cfg:
        return fallback

    action_desc = format_today_summary(today_trades)
    diff_str = f"Jed +${spy_diff_dollars:,.0f}" if spy_diff_dollars >= 0 else f"Jed -${abs(spy_diff_dollars):,.0f}"
    prompt = f"""You are Jed, a plain-spoken mid-level plumber investing your $100k inheritance against the S&P 500 (SPY).
As-of Date: {as_of_date} (Day {day_number})
Score vs SPY: {diff_str} ({streak_label})
{action_desc}
Cash on hand: ${cash:,.0f}

Write ONE short, punchy first-person line (max 15 words) in natural plumber talk reacting to today.
Rules:
- No Wall Street jargon (no "alpha", "EV/EBITDA", "DCF", "MAE", "basis points").
- No hashtags, no emojis, no dates or years.
- Sound grounded, funny, and human—like "Cheap enough for me." or "Keeping my wrench in the bag today."

Return ONLY valid JSON: {{"line": "<your short quote>"}}"""
    try:
        parsed = extract_json(call_llm(prompt, llm_cfg))
        line = str(parsed.get("line", "")).strip().strip('"').strip("'")
        if (
            line
            and len(line) <= 140
            and not _JARGON_RE.search(line)
            and not validate_reasoning_text(line, as_of_date)
        ):
            return line
    except Exception:
        pass
    return fallback


def build_daily_squares(history: list[dict]) -> list[dict]:
    """Build one Wordle-style square per day: beat SPY (🟩), behind SPY (🟥), or tied (⬜)."""
    squares = []
    for h in history:
        jed_val = float(h.get("jed_value", 0.0))
        spy_val = h.get("benchmarks", {}).get("SPY", {}).get("value")
        diff = 0.0 if spy_val is None else round(jed_val - float(spy_val), 2)
        if diff > 0.01:
            res, emoji = "W", "🟩"
        elif diff < -0.01:
            res, emoji = "L", "🟥"
        else:
            res, emoji = "T", "⬜"
        squares.append({
            "date": h["date"],
            "result": res,
            "emoji": emoji,
            "diff_dollars": diff,
        })
    return squares


def compute_spy_streak(daily_squares: list[dict]) -> dict:
    """Compute Jed's current consecutive-day streak ahead of or behind SPY."""
    if not daily_squares:
        return {"direction": "tied", "days": 0, "label": "Tied with SPY"}
    latest = daily_squares[-1]["result"]
    if latest == "T":
        return {"direction": "tied", "days": 0, "label": "Tied with SPY"}
    count = 0
    for sq in reversed(daily_squares):
        if sq["result"] == latest:
            count += 1
        else:
            break
    unit = "day" if count == 1 else "days"
    if latest == "W":
        return {"direction": "ahead", "days": count, "label": f"{count} {unit} ahead of SPY"}
    return {"direction": "behind", "days": count, "label": f"{count} {unit} behind SPY"}


def detect_lead_change(daily_squares: list[dict]) -> bool:
    """Return True if Jed and SPY swapped the lead compared to the previous tracked day."""
    if len(daily_squares) < 2:
        return False
    prev_res = daily_squares[-2]["result"]
    curr_res = daily_squares[-1]["result"]
    return prev_res in {"W", "L"} and curr_res in {"W", "L"} and prev_res != curr_res


def append_research_log(data_dir: Path, entry: dict) -> list[dict]:
    """Append or update today's research log entry in data/jed_log.jsonl (one entry per research day)."""
    log_path = data_dir / "jed_log.jsonl"
    data_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    if log_path.exists():
        rows = [
            json.loads(line)
            for line in log_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    if rows and rows[-1].get("date") == entry["date"]:
        rows[-1] = entry
    else:
        rows.append(entry)
    log_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return rows


def update_jed_portfolio(
    data_dir: Path,
    run_date: str,
    items: list[dict],
    benchmark_prices: dict[str, float],
    llm_cfg: dict | None = None,
    model_label: str = "ollama:qwen3:8b",
    winner: dict | None = None,
    price_lookup=None,
    autoresearch_notes: list[dict] | None = None,
    strategy_weights: dict[str, float] | None = None,
    model_checkpoint_sha: str = "",
) -> dict:
    """Update Jed's portfolio, shadow indexes, and daily research log, enforcing max 1 trade batch/day."""
    port_path = data_dir / "jed_portfolio.json"
    trades_path = data_dir / "jed_trades.jsonl"
    data_dir.mkdir(parents=True, exist_ok=True)
    lookup_fn = price_lookup or fetch_spot_price

    current_prices = {
        it["bundle"]["ticker"]: float(it["bundle"]["price"])
        for it in items
        if it["bundle"].get("price") and float(it["bundle"]["price"]) > 0
    }
    for sym, px in (benchmark_prices or {}).items():
        if px and float(px) > 0 and sym not in current_prices:
            current_prices[sym] = float(px)
    item_by_ticker = {it["bundle"]["ticker"]: it for it in items}

    existing_trades: list[dict] = []
    if trades_path.exists():
        existing_trades = [
            json.loads(line)
            for line in trades_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    if not port_path.exists():
        start_date = run_date
        period_deposit = 0.0
        total_contributed = INITIAL_INHERITANCE
        state = {
            "start_date": start_date,
            "last_updated": run_date,
            "last_trade_date": "",
            "total_contributed": round(total_contributed, 2),
            "cash": round(total_contributed, 2),
            "holdings": {},
            "shadow_indexes": {
                b: round(total_contributed / benchmark_prices[b], 6)
                for b in BENCHMARKS
                if b in benchmark_prices and benchmark_prices[b] > 0
            },
            "history": [],
        }
    else:
        state = json.loads(port_path.read_text(encoding="utf-8"))
        start_date = state["start_date"]
        period_deposit = monthly_deposit_between(state["last_updated"], run_date)
        if period_deposit > 0:
            state["total_contributed"] = round(state["total_contributed"] + period_deposit, 2)
            state["cash"] = round(state["cash"] + period_deposit, 2)
            for b, p in benchmark_prices.items():
                if p > 0:
                    prev_shares = state["shadow_indexes"].get(b, 0.0)
                    state["shadow_indexes"][b] = round(prev_shares + (period_deposit / p), 6)
        if run_date > state["last_updated"]:
            state["last_updated"] = run_date

    # Enforce MAX_TX_BATCHES_PER_DAY = 1 via BOTH last_trade_date AND jed_trades.jsonl
    already_traded_today = (
        state.get("last_trade_date", "") == run_date
        or any(tr.get("date") == run_date for tr in existing_trades)
    )
    can_trade_today = not already_traded_today

    new_trades = []
    research_note = ""
    decision_meta: dict[str, str] = {"decision_source": "skipped_already_traded", "llm_error": ""}
    if can_trade_today:
        orders, research_note = decide_daily_trades(
            state,
            items,
            period_deposit,
            llm_cfg,
            as_of_date=run_date,
            benchmark_prices=benchmark_prices,
            price_lookup=lookup_fn,
            autoresearch_notes=autoresearch_notes,
            strategy_weights=strategy_weights,
            decision_meta=decision_meta,
        )
        # Execute SELLs before BUYs so freed proceeds are available for reinvestment
        ordered = sorted(orders, key=lambda o: 0 if o.get("action") == "SELL" else 1)
        for order in ordered:
            act, t, amt, px = order["action"], order["ticker"], float(order["amount"]), float(order["price"])
            if act == "SELL" and t in state["holdings"] and px > 0 and amt > 0:
                h = state["holdings"][t]
                sell_shares = min(h["shares"], round(amt / px, 6))
                if sell_shares > 0:
                    proceeds = round(sell_shares * px, 2)
                    rem = round(h["shares"] - sell_shares, 6)
                    if rem <= 0.000001:
                        del state["holdings"][t]
                    else:
                        state["holdings"][t]["shares"] = rem
                    state["cash"] = round(state["cash"] + proceeds, 2)
                    trade_rec = {
                        "date": run_date,
                        "action": "SELL",
                        "ticker": t,
                        "shares": sell_shares,
                        "price": round(px, 2),
                        "amount": proceeds,
                        "upside_3y_pct": order.get("upside_3y_pct", 0.0),
                        "model": model_label,
                        "decision_source": decision_meta.get("decision_source", ""),
                        "reason": order.get("reason", ""),
                    }
                    if model_checkpoint_sha:
                        trade_rec["model_checkpoint_sha"] = model_checkpoint_sha
                    new_trades.append(trade_rec)
            elif act == "BUY" and px > 0 and amt > 0:
                capped_amt = min(round(amt, 2), round(state["cash"], 2))
                if capped_amt < 1.0:
                    continue
                shares = round(capped_amt / px, 6)
                cost = round(shares * px, 2)
                if cost > state["cash"] + 0.01:
                    shares = round((state["cash"] - 0.01) / px, 6)
                    cost = round(shares * px, 2)
                if shares <= 0 or cost > state["cash"]:
                    continue
                h = state["holdings"].get(t, {"shares": 0.0, "avg_cost": 0.0})
                total_shares = round(h["shares"] + shares, 6)
                total_cost = h["shares"] * h["avg_cost"] + cost
                state["holdings"][t] = {
                    "shares": total_shares,
                    "avg_cost": round(total_cost / total_shares, 2) if total_shares > 0 else 0.0,
                }
                state["cash"] = round(max(0.0, state["cash"] - cost), 2)
                trade_rec = {
                    "date": run_date,
                    "action": "BUY",
                    "ticker": t,
                    "shares": shares,
                    "price": round(px, 2),
                    "amount": cost,
                    "upside_3y_pct": order.get("upside_3y_pct", 0.0),
                    "model": model_label,
                    "decision_source": decision_meta.get("decision_source", ""),
                    "reason": order.get("reason", ""),
                }
                if model_checkpoint_sha:
                    trade_rec["model_checkpoint_sha"] = model_checkpoint_sha
                new_trades.append(trade_rec)
        if new_trades:
            state["last_trade_date"] = run_date
            with trades_path.open("a", encoding="utf-8") as f:
                for tr in new_trades:
                    f.write(json.dumps(tr) + "\n")

    # Reload full trade ledger and backfill missing metadata if needed
    trades_list = []
    if trades_path.exists():
        raw_lines = [json.loads(line) for line in trades_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        updated = False
        for tr in raw_lines:
            if not tr.get("reason") and tr.get("ticker") in item_by_ticker:
                px = float(tr.get("price") or current_prices.get(tr["ticker"], 0.0))
                tr["reason"] = _validated_trade_reason(
                    _llm_reason_for_item(item_by_ticker[tr["ticker"]]),
                    item_by_ticker[tr["ticker"]],
                    tr.get("date", run_date),
                    px,
                )
                updated = True
            if not tr.get("model"):
                tr["model"] = model_label
                updated = True
            trades_list.append(tr)
        if updated:
            trades_path.write_text("\n".join(json.dumps(tr) for tr in trades_list) + "\n", encoding="utf-8")

    # Mark-to-market values
    holdings_value = 0.0
    holdings_view = []
    for t, h in state["holdings"].items():
        px = current_prices.get(t)
        if px is None:
            px = lookup_fn(t) or h["avg_cost"]
            current_prices[t] = px
        val = round(h["shares"] * px, 2)
        cost_basis = round(h["shares"] * h["avg_cost"], 2)
        holdings_value += val
        holdings_view.append({
            "ticker": t,
            "shares": h["shares"],
            "avg_cost": h["avg_cost"],
            "price": round(px, 2),
            "value": val,
            "pnl": round(val - cost_basis, 2),
            "pnl_pct": round(((val - cost_basis) / cost_basis * 100.0) if cost_basis else 0.0, 2),
        })

    jed_total = round(state["cash"] + holdings_value, 2)
    contrib = state["total_contributed"]
    jed_ret_pct = round(((jed_total - contrib) / contrib * 100.0) if contrib else 0.0, 2)
    cash_pct = round((state["cash"] / jed_total * 100.0) if jed_total else 0.0, 1)

    actual_weights: dict[str, float] = {}
    if jed_total > 0:
        for h in holdings_view:
            actual_weights[h["ticker"]] = round(h["value"] / jed_total, 4)
        if state["cash"] > 0:
            actual_weights["CASH"] = round(state["cash"] / jed_total, 4)
    model_target_weights = {
        str(k): round(float(v), 4)
        for k, v in (strategy_weights or {}).items()
    }
    model_val_score = (winner or {}).get("score")

    bench_view = {}
    for b, shares in state["shadow_indexes"].items():
        px = benchmark_prices.get(b)
        if px:
            val = round(shares * px, 2)
            bench_view[b] = {
                "value": val,
                "return_pct": round(((val - contrib) / contrib * 100.0) if contrib else 0.0, 2),
                "alpha_vs_jed_pct": round(jed_ret_pct - ((val - contrib) / contrib * 100.0), 2),
                "diff_dollars": round(jed_total - val, 2),
            }

    today_trades = [tr for tr in trades_list if tr.get("date") == run_date]
    spy_val = bench_view.get("SPY", {}).get("value", jed_total)
    spy_diff_dollars = round(jed_total - spy_val, 2)

    prev_snapshot = state["history"][-1] if state["history"] and state["history"][-1]["date"] == run_date else None
    snapshot = {
        "date": run_date,
        "monthly_contribution": MONTHLY_CONTRIBUTION,
        "period_deposit": period_deposit,
        "total_contributed": contrib,
        "cash": state["cash"],
        "cash_pct": cash_pct,
        "jed_value": jed_total,
        "jed_return_pct": jed_ret_pct,
        "benchmarks": bench_view,
        "model_checkpoint_sha": model_checkpoint_sha,
        "model_val_score": model_val_score,
        "model_target_weights": model_target_weights,
        "actual_weights": actual_weights,
        "decision_source": decision_meta.get("decision_source", ""),
    }
    if decision_meta.get("llm_error"):
        snapshot["llm_error"] = decision_meta["llm_error"]
    if not state["history"] or state["history"][-1]["date"] != run_date:
        state["history"].append(snapshot)
    else:
        state["history"][-1] = snapshot

    day_number = len(state["history"])
    daily_squares = build_daily_squares(state["history"])
    streak = compute_spy_streak(daily_squares)
    lead_changed = detect_lead_change(daily_squares)

    today_summary = format_today_summary(today_trades)
    if prev_snapshot and prev_snapshot.get("jed_line") and not new_trades and not llm_cfg:
        jed_line = prev_snapshot["jed_line"]
    else:
        jed_line = generate_jed_daily_line(
            today_trades=today_trades,
            day_number=day_number,
            spy_diff_dollars=spy_diff_dollars,
            streak_label=streak["label"],
            cash=state["cash"],
            as_of_date=run_date,
            llm_cfg=llm_cfg,
        )

    if not research_note:
        if prev_snapshot and prev_snapshot.get("research_note"):
            research_note = prev_snapshot["research_note"]
        else:
            ranked_brief = []
            for it in items:
                t = it["bundle"]["ticker"]
                p = current_prices.get(t)
                if p:
                    t3y = float(it["analysis"]["predictions"]["3y"]["price"])
                    ranked_brief.append(((t3y - p) / p, t, p, t3y, ""))
            ranked_brief.sort(reverse=True)
            research_note = _default_research_note(run_date, ranked_brief, today_trades, state["cash"])

    snapshot["today_summary"] = today_summary
    snapshot["jed_line"] = jed_line
    snapshot["research_note"] = research_note
    state["history"][-1] = snapshot

    port_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    # Always write a daily research log entry (even on days when Jed does not trade)
    log_entry = {
        "date": run_date,
        "day_number": day_number,
        "action_summary": today_summary,
        "traded": bool(today_trades),
        "trade_count": len(today_trades),
        "jed_line": jed_line,
        "research_note": research_note,
        "strategy_id": (winner or {}).get("strategy_id", ""),
        "strategy_name": (winner or {}).get("strategy_name", ""),
        "model_checkpoint_sha": model_checkpoint_sha,
        "model_val_score": model_val_score,
        "model_target_weights": model_target_weights,
        "actual_weights": actual_weights,
        "decision_source": decision_meta.get("decision_source", ""),
        "jed_value": jed_total,
        "spy_value": spy_val,
        "spy_diff_dollars": spy_diff_dollars,
        "cash": state["cash"],
        "model": model_label,
    }
    if decision_meta.get("llm_error"):
        log_entry["llm_error"] = decision_meta["llm_error"]
    research_log = append_research_log(data_dir, log_entry)

    grade = compute_jed_grade(jed_ret_pct, bench_view, holdings_view, days_tracked=day_number)
    chart_series = build_portfolio_chart_series(state["history"], BENCHMARKS)

    return {
        **snapshot,
        "start_date": start_date,
        "day_number": day_number,
        "spy_value": spy_val,
        "spy_diff_dollars": spy_diff_dollars,
        "daily_squares": daily_squares,
        "streak": streak,
        "lead_changed": lead_changed,
        "holdings": holdings_view,
        "new_trades": new_trades,
        "today_trades": today_trades,
        "recent_trades": trades_list[-15:],
        "all_trades": trades_list,
        "today_log": log_entry,
        "research_log": research_log[-20:],
        "history": state["history"],
        "grade": grade,
        "chart_series": chart_series,
    }


def compute_jed_grade(
    jed_ret_pct: float,
    bench_view: dict,
    holdings: list[dict],
    days_tracked: int = 1,
) -> dict:
    """Compute a letter grade (A+ to F) for Jed's portfolio — held until Day 30 so early noise isn't graded."""
    alphas = [v["alpha_vs_jed_pct"] for v in bench_view.values() if "alpha_vs_jed_pct" in v]
    avg_alpha = round(sum(alphas) / len(alphas), 2) if alphas else 0.0

    if days_tracked < GRADE_MIN_DAYS:
        return {
            "letter": None,
            "pending": True,
            "days_tracked": days_tracked,
            "unlock_day": GRADE_MIN_DAYS,
            "avg_alpha_pct": avg_alpha,
            "note": f"Report card unlocks on Day {GRADE_MIN_DAYS} (Day {days_tracked} of {GRADE_MIN_DAYS}).",
        }

    if not holdings:
        return {
            "letter": "C",
            "pending": False,
            "days_tracked": days_tracked,
            "unlock_day": GRADE_MIN_DAYS,
            "avg_alpha_pct": avg_alpha,
            "note": "Sitting in cash—not deployed yet.",
        }
    if avg_alpha >= 5.0:
        letter, note = "A+", f"Crushing the indexes by {avg_alpha:+.2f}% avg alpha over {days_tracked} days."
    elif avg_alpha >= 2.0:
        letter, note = "A", f"Beating the indexes by {avg_alpha:+.2f}% avg alpha over {days_tracked} days."
    elif avg_alpha >= -1.0:
        letter, note = "B", f"Tracking right with the indexes ({avg_alpha:+.2f}% avg alpha over {days_tracked} days)."
    elif avg_alpha >= -3.0:
        letter, note = "C", f"Slightly behind the indexes ({avg_alpha:+.2f}% avg alpha over {days_tracked} days)."
    elif avg_alpha >= -6.0:
        letter, note = "D", f"Lagging the indexes ({avg_alpha:+.2f}% avg alpha over {days_tracked} days)."
    else:
        letter, note = "F", f"Getting smoked by the indexes ({avg_alpha:+.2f}% avg alpha over {days_tracked} days)."

    return {
        "letter": letter,
        "pending": False,
        "days_tracked": days_tracked,
        "unlock_day": GRADE_MIN_DAYS,
        "avg_alpha_pct": avg_alpha,
        "note": note,
    }


def build_portfolio_chart_series(jed_history: list[dict], benchmarks: list[str] = BENCHMARKS) -> dict:
    """Build Day-1-forward chart series from Jed's live history (expands as days accumulate)."""
    series: dict[str, list[tuple[str, float]]] = {"JED": []}
    for b in benchmarks:
        series[b] = []
    for h in jed_history:
        d = h["date"]
        series["JED"].append((d, round(float(h["jed_value"]), 2)))
        for b in benchmarks:
            bval = h.get("benchmarks", {}).get(b, {}).get("value")
            if bval is not None:
                series[b].append((d, round(float(bval), 2)))
    return {k: v for k, v in series.items() if v}

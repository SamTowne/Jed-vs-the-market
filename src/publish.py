"""Render 5-second scoreboard (README.md, docs/index.html, out/digest.md), How It Works page, research log, weekly recap, and PDF."""

from __future__ import annotations

import datetime as dt
import html
import json
import subprocess
from pathlib import Path

REPO_SLUG = "SamTowne/Jed-vs-the-market"
LIVE_URL = "https://samtowne.github.io/Jed-vs-the-market/"
RELEASES_URL = f"https://github.com/{REPO_SLUG}/releases"

HERO_TITLE = "Jed vs. The Market"
HERO_PITCH = (
    "A mid-level plumber puts his $100,000 inheritance up against the S&P 500 (SPY)—adding "
    "$2,000/month from his income, choosing freely whether to invest or hold cash, and logging every research run in public git."
)
DISCLAIMER = (
    "NOT FINANCIAL ADVICE: Jed is a simulation and an open-source experiment. "
    "Do not bet your plumbing money based on a local LLM."
)


def load_bakeoff_adjustments(data_dir: Path) -> list[str]:
    """Return bullet lines summarizing the latest Karpathy autoresearch experiments (or legacy bake-off)."""
    notes_path = data_dir / "research_notes.jsonl"
    if notes_path.exists():
        notes = [json.loads(line) for line in notes_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if notes:
            bullets = []
            for r in notes[-5:]:
                status = "KEPT" if r.get("kept") else "DISCARDED"
                name = r.get("strategy_name") or "train.py"
                score = r.get("challenger_score")
                score_str = f" (score {score})" if score is not None else ""
                bullets.append(f"**{status} — {name}**{score_str}: {r.get('research_note', r.get('hypothesis', ''))}")
            return bullets

    exp_path = data_dir / "autoresearch_experiments.jsonl"
    if not exp_path.exists():
        return ["No autoresearch experiments logged yet."]
    rows = [json.loads(line) for line in exp_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        return ["No autoresearch experiments logged yet."]
    latest_ts = rows[-1].get("timestamp", "")[:10]
    latest_batch = [r for r in rows if r.get("timestamp", "").startswith(latest_ts)][-3:]
    bullets = []
    for r in latest_batch:
        status = "WINNER (active)" if r.get("kept") else "RUNNER-UP"
        windows = f", {r['eval_windows']} windows" if r.get("eval_windows") else ""
        bullets.append(
            f"**{status} — {r['strategy_name']}** (`{r['strategy_id']}`): "
            f"rolling walk-forward MAE {r['walk_forward_mae_pct']}%, range hit {r['range_hit_rate_pct']}% "
            f"({r['samples']} samples{windows})."
        )
    return bullets


# Backwards-compatible alias
load_autoresearch_adjustments = load_bakeoff_adjustments


def _fmt_signed_dollars(amount: float, whole: bool = False) -> str:
    sign = "+" if amount >= 0 else "-"
    if whole:
        return f"{sign}${abs(amount):,.0f}"
    return f"{sign}${abs(amount):,.2f}"


def _format_lead_headline(spy_diff: float, whole: bool = True) -> str:
    if abs(spy_diff) < 0.50:
        return "Tied"
    if spy_diff > 0:
        return f"Jed {_fmt_signed_dollars(spy_diff, whole=whole)}"
    return f"SPY +${abs(spy_diff):,.0f}" if whole else f"SPY +${abs(spy_diff):,.2f}"


def render_1y_svg_chart(
    chart_series: dict[str, list[tuple[str, float]]],
    include_keys: list[str] | None = None,
) -> str:
    """Render a dark-mode SVG chart starting on Day 1 (expands as live days accumulate)."""
    colors = {"JED": "#3fb950", "SPY": "#58a6ff", "QQQ": "#f0883e", "DIA": "#8b949e"}
    keys = include_keys if include_keys is not None else list(chart_series.keys())
    valid = {k: chart_series[k] for k in keys if k in chart_series and len(chart_series[k]) >= 1}
    if not valid:
        return "<div class='sub'>Portfolio chart will populate after Day 1 runs.</div>"

    all_vals = [pt[1] for pts in valid.values() for pt in pts]
    vmin, vmax = min(all_vals), max(all_vals)
    if vmax <= vmin:
        vmax = vmin + 1.0
    pad = max((vmax - vmin) * 0.15, 10.0)
    vmin_plot, vmax_plot = vmin - pad, vmax + pad

    w, h, pad_l, pad_r, pad_t, pad_b = 880, 230, 68, 20, 22, 32
    plot_w, plot_h = w - pad_l - pad_r, h - pad_t - pad_b

    legend = []
    max_pts = max(len(v) for v in valid.values())
    if max_pts < 2:
        bars = []
        names = list(valid.keys())
        step = plot_w / max(len(names), 1)
        for idx, name in enumerate(names):
            color = colors.get(name, "#e6edf3")
            dt_str, val = valid[name][-1]
            cx = pad_l + step * (idx + 0.5)
            cy = pad_t + (1.0 - (val - vmin_plot) / (vmax_plot - vmin_plot)) * plot_h
            bars.append(
                f"<line x1='{cx:.1f}' y1='{h - pad_b}' x2='{cx:.1f}' y2='{cy:.1f}' stroke='{color}' stroke-width='12' stroke-linecap='round' opacity='0.88' />"
                f"<circle cx='{cx:.1f}' cy='{cy:.1f}' r='6' fill='{color}' />"
                f"<text x='{cx:.1f}' y='{cy - 12:.1f}' text-anchor='middle' font-size='11.5' font-weight='700' fill='{color}'>${val:,.0f}</text>"
                f"<text x='{cx:.1f}' y='{h - 10}' text-anchor='middle' font-size='11' fill='#e6edf3'>{html.escape(name)} ({dt_str})</text>"
            )
            legend.append(f"<span style='color:{color}; font-weight:600;'>&#9632; {html.escape(name)}: ${val:,.2f}</span>")
        return (
            f"<div style='margin:8px 0 6px; display:flex; gap:16px; flex-wrap:wrap; font-size:12px;'>{''.join(legend)}</div>"
            f"<svg viewBox='0 0 {w} {h}' style='width:100%; height:auto; background:#0d1117; border:1px solid #30363d; border-radius:8px;'>"
            f"<text x='{pad_l}' y='{pad_t + 10}' font-size='11' fill='#8b949e'>Day 1 Starting Line (expands daily into a live line chart)</text>"
            f"{''.join(bars)}</svg>"
        )

    polylines = []
    for name, pts in valid.items():
        if len(pts) < 2:
            continue
        color = colors.get(name, "#e6edf3")
        stroke_w = "3" if name == "JED" else "2"
        dash = "" if name == "JED" else "stroke-dasharray='5 3'"
        coords = []
        n = len(pts)
        for i, (_, val) in enumerate(pts):
            x = pad_l + (i / (n - 1)) * plot_w
            y = pad_t + (1.0 - (val - vmin_plot) / (vmax_plot - vmin_plot)) * plot_h
            coords.append(f"{x:.1f},{y:.1f}")
        polylines.append(f"<polyline fill='none' stroke='{color}' stroke-width='{stroke_w}' {dash} points='{' '.join(coords)}' />")
        start_val = pts[0][1]
        end_val = pts[-1][1]
        delta = end_val - start_val
        legend.append(
            f"<span style='color:{color}; font-weight:600;'>&#9632; {html.escape(name)}: ${end_val:,.0f} ({_fmt_signed_dollars(delta, whole=True)})</span>"
        )

    y_mid = (vmin_plot + vmax_plot) / 2.0
    first_date = next(iter(valid.values()))[0][0]
    last_date = next(iter(valid.values()))[-1][0]

    return (
        f"<div style='margin:8px 0 6px; display:flex; gap:16px; flex-wrap:wrap; font-size:12px;'>{''.join(legend)}</div>"
        f"<svg viewBox='0 0 {w} {h}' style='width:100%; height:auto; background:#0d1117; border:1px solid #30363d; border-radius:8px;'>"
        f"<line x1='{pad_l}' y1='{pad_t}' x2='{w - pad_r}' y2='{pad_t}' stroke='#21262d' />"
        f"<line x1='{pad_l}' y1='{pad_t + plot_h / 2:.1f}' x2='{w - pad_r}' y2='{pad_t + plot_h / 2:.1f}' stroke='#21262d' />"
        f"<line x1='{pad_l}' y1='{h - pad_b}' x2='{w - pad_r}' y2='{h - pad_b}' stroke='#21262d' />"
        f"<text x='8' y='{pad_t + 4}' font-size='11' fill='#8b949e'>${vmax_plot / 1000:.1f}k</text>"
        f"<text x='8' y='{pad_t + plot_h / 2 + 4:.1f}' font-size='11' fill='#8b949e'>${y_mid / 1000:.1f}k</text>"
        f"<text x='8' y='{h - pad_b + 4:.1f}' font-size='11' fill='#8b949e'>${vmin_plot / 1000:.1f}k</text>"
        f"<text x='{pad_l}' y='{h - 8}' font-size='11' fill='#8b949e'>{first_date}</text>"
        f"<text x='{w - pad_r - 70}' y='{h - 8}' font-size='11' fill='#8b949e'>{last_date}</text>"
        f"{''.join(polylines)}</svg>"
    )


def render_bakeoff_svg(winner: dict) -> str:
    """Render a dark-mode inline SVG diagram explaining the Karpathy Autoresearch & Jed pipeline (How It Works page)."""
    strat = html.escape(winner.get("strategy_name", "train.py"))
    score = winner.get("score", "—")
    return f"""<svg viewBox="0 0 880 140" style="width:100%; height:auto; background:#0d1117; border:1px solid #30363d; border-radius:8px;">
  <defs><marker id="arr" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0,0 L0,6 L7,3 z" fill="#3fb950"/></marker></defs>
  <rect x="16" y="25" width="150" height="86" rx="8" fill="#161b22" stroke="#3fb950" stroke-width="1.5"/>
  <text x="91" y="52" text-anchor="middle" font-size="12" font-weight="700" fill="#3fb950">1. Jed's Cashflow</text>
  <text x="91" y="72" text-anchor="middle" font-size="11" fill="#e6edf3">$100k Inheritance</text>
  <text x="91" y="90" text-anchor="middle" font-size="11" fill="#8b949e">+ $2,000/mo Income</text>
  <line x1="166" y1="68" x2="196" y2="68" stroke="#3fb950" stroke-width="2" marker-end="url(#arr)"/>

  <rect x="200" y="25" width="160" height="86" rx="8" fill="#161b22" stroke="#3fb950" stroke-width="1.5"/>
  <text x="280" y="52" text-anchor="middle" font-size="12" font-weight="700" fill="#3fb950">2. Market Universe</text>
  <text x="280" y="72" text-anchor="middle" font-size="11" fill="#e6edf3">Stocks &amp; Sector ETFs</text>
  <text x="280" y="90" text-anchor="middle" font-size="11" fill="#8b949e">Owned by train.py</text>
  <line x1="360" y1="68" x2="390" y2="68" stroke="#3fb950" stroke-width="2" marker-end="url(#arr)"/>

  <rect x="394" y="25" width="175" height="86" rx="8" fill="#12261e" stroke="#3fb950" stroke-width="2"/>
  <text x="481" y="50" text-anchor="middle" font-size="12" font-weight="700" fill="#3fb950">3. Karpathy Autoresearch</text>
  <text x="481" y="69" text-anchor="middle" font-size="10.5" fill="#e6edf3">train.py + eval_harness.py</text>
  <text x="481" y="87" text-anchor="middle" font-size="10" fill="#3fb950">Active: {strat[:22]}</text>
  <text x="481" y="102" text-anchor="middle" font-size="10" fill="#8b949e">(OOS Score: {score})</text>
  <line x1="569" y1="68" x2="599" y2="68" stroke="#3fb950" stroke-width="2" marker-end="url(#arr)"/>

  <rect x="603" y="25" width="130" height="86" rx="8" fill="#161b22" stroke="#3fb950" stroke-width="1.5"/>
  <text x="668" y="52" text-anchor="middle" font-size="12" font-weight="700" fill="#3fb950">4. Decide &amp; Log</text>
  <text x="668" y="72" text-anchor="middle" font-size="11" fill="#e6edf3">Stock, ETF, or Cash</text>
  <text x="668" y="90" text-anchor="middle" font-size="11" fill="#8b949e">Log Every Run</text>
  <line x1="733" y1="68" x2="758" y2="68" stroke="#3fb950" stroke-width="2" marker-end="url(#arr)"/>

  <rect x="762" y="25" width="102" height="86" rx="8" fill="#161b22" stroke="#3fb950" stroke-width="1.5"/>
  <text x="813" y="52" text-anchor="middle" font-size="12" font-weight="700" fill="#3fb950">5. Scoreboard</text>
  <text x="813" y="72" text-anchor="middle" font-size="11" fill="#e6edf3">Jed vs. SPY</text>
  <text x="813" y="90" text-anchor="middle" font-size="11" fill="#8b949e">Dollars &amp; Streaks</text>
</svg>"""


# Backwards-compatible alias
render_autoresearch_svg = render_bakeoff_svg


def render_weekly_recap(
    out_dir: Path,
    run_date: str,
    jed: dict,
) -> Path:
    """Render a concise 7-day weekly recap markdown summary in out/weekly_recap.md."""
    out_dir.mkdir(parents=True, exist_ok=True)
    history = jed.get("history") or []
    week_hist = history[-7:] if history else []
    squares = jed.get("daily_squares") or []
    week_squares = squares[-7:] if squares else []
    square_strip = "".join(s["emoji"] for s in week_squares) or "⬜"
    wins = sum(1 for s in week_squares if s["result"] == "W")
    losses = sum(1 for s in week_squares if s["result"] == "L")

    end_dt = dt.date.fromisoformat(run_date)
    start_dt = end_dt - dt.timedelta(days=6)
    week_trades = [
        tr for tr in jed.get("all_trades", jed.get("recent_trades", []))
        if start_dt.isoformat() <= tr.get("date", "") <= run_date
    ]

    jed_val = float(jed["jed_value"])
    spy_val = float(jed.get("spy_value", jed.get("benchmarks", {}).get("SPY", {}).get("value", jed_val)))
    spy_diff = round(jed_val - spy_val, 2)
    streak_label = jed.get("streak", {}).get("label", "Tied with SPY")
    day_num = jed.get("day_number", max(1, len(history)))
    cash_pct = jed.get("cash_pct", round((jed["cash"] / jed_val * 100.0) if jed_val else 0.0, 1))

    if len(week_hist) >= 2:
        first_diff = round(
            float(week_hist[0]["jed_value"])
            - float(week_hist[0].get("benchmarks", {}).get("SPY", {}).get("value", week_hist[0]["jed_value"])),
            2,
        )
        week_swing = round(spy_diff - first_diff, 2)
        week_swing_line = f"- **7-Day Swing vs. SPY:** {_fmt_signed_dollars(week_swing, whole=True)}"
    else:
        week_swing_line = f"- **Cumulative Lead vs. SPY:** {_format_lead_headline(spy_diff, whole=True)}"

    if week_trades:
        trade_lines = [
            f"- `{tr['date']}` **{tr['action']} {tr['ticker']}** (${tr['amount']:,.0f})"
            for tr in week_trades
        ]
    else:
        trade_lines = ["- Jed did nothing all week. Long-term investing is mostly sitting tight."]

    recap_md = "\n".join([
        f"# ⚡ Jed Weekly Recap · Day {day_num} ({run_date})",
        "",
        f"> 🔧 **Jed ${jed_val:,.0f}** · SPY ${spy_val:,.0f} · **{_format_lead_headline(spy_diff, whole=True)}**",
        f"> {square_strip} **{streak_label}** ({wins}W–{losses}L this week)",
        "",
        week_swing_line,
        f"- **Cash:** ${jed['cash']:,.0f} ({cash_pct:.1f}% of portfolio)",
        "",
        "## Trades This Week",
        *trade_lines,
        "",
        f"Full live scoreboard: {LIVE_URL}",
    ])
    recap_path = out_dir / "weekly_recap.md"
    recap_path.write_text(recap_md + "\n", encoding="utf-8")
    return recap_path


def _normalize_jed_view(jed: dict, run_date: str) -> dict:
    """Fill safe defaults if a caller passes a minimal jed dict (e.g., in unit tests)."""
    jed_val = float(jed["jed_value"])
    benchmarks = jed.get("benchmarks", {})
    spy_val = float(jed.get("spy_value", benchmarks.get("SPY", {}).get("value", jed_val)))
    spy_diff = round(float(jed.get("spy_diff_dollars", jed_val - spy_val)), 2)
    day_number = int(jed.get("day_number", max(1, len(jed.get("history", [])))))
    start_date = jed.get("start_date", run_date)
    cash = float(jed.get("cash", 0.0))
    cash_pct = float(jed.get("cash_pct", round((cash / jed_val * 100.0) if jed_val else 0.0, 1)))

    if "today_trades" in jed:
        today_trades = list(jed["today_trades"])
    else:
        today_trades = [tr for tr in jed.get("recent_trades", []) if tr.get("date") == run_date]
    recent_trades = list(jed.get("recent_trades", today_trades))

    daily_squares = jed.get("daily_squares")
    if not daily_squares:
        emoji = "🟩" if spy_diff > 0.01 else ("🟥" if spy_diff < -0.01 else "⬜")
        res = "W" if spy_diff > 0.01 else ("L" if spy_diff < -0.01 else "T")
        daily_squares = [{"date": run_date, "result": res, "emoji": emoji, "diff_dollars": spy_diff}]

    streak = jed.get("streak")
    if not streak:
        if spy_diff > 0.01:
            streak = {"direction": "ahead", "days": 1, "label": "1 day ahead of SPY"}
        elif spy_diff < -0.01:
            streak = {"direction": "behind", "days": 1, "label": "1 day behind SPY"}
        else:
            streak = {"direction": "tied", "days": 0, "label": "Tied with SPY"}

    today_summary = jed.get("today_summary")
    if not today_summary:
        if not today_trades:
            today_summary = "Today: Jed did nothing."
        else:
            buys = list(dict.fromkeys(tr["ticker"] for tr in today_trades if tr.get("action") == "BUY"))
            sells = list(dict.fromkeys(tr["ticker"] for tr in today_trades if tr.get("action") == "SELL"))
            parts = []
            if buys:
                parts.append(f"bought {', '.join(buys)}")
            if sells:
                parts.append(f"sold {', '.join(sells)}")
            today_summary = f"Today: {'; '.join(parts)}."

    jed_line = jed.get("jed_line") or (
        "Cheap enough for me." if today_trades else "Nothing worth swinging a wrench at today—holding steady."
    )
    research_note = jed.get("research_note") or (
        f"Ran research on {run_date}. {today_summary}"
    )
    research_log = list(jed.get("research_log") or [{
        "date": run_date,
        "day_number": day_number,
        "action_summary": today_summary,
        "traded": bool(today_trades),
        "jed_line": jed_line,
        "research_note": research_note,
    }])

    grade = jed.get("grade") or {
        "letter": None,
        "pending": True,
        "days_tracked": day_number,
        "unlock_day": 30,
        "note": f"Report card unlocks on Day 30 (Day {day_number} of 30).",
    }

    return {
        **jed,
        "start_date": start_date,
        "day_number": day_number,
        "spy_value": spy_val,
        "spy_diff_dollars": spy_diff,
        "cash": cash,
        "cash_pct": cash_pct,
        "today_trades": today_trades,
        "recent_trades": recent_trades,
        "daily_squares": daily_squares,
        "streak": streak,
        "today_summary": today_summary,
        "jed_line": jed_line,
        "research_note": research_note,
        "research_log": research_log,
        "grade": grade,
    }


def _render_how_it_works_md(
    run_date: str,
    model_label: str,
    winner: dict,
    jed: dict,
    adjustments: list[str],
    matrix: dict,
) -> str:
    """Render HOW_IT_WORKS.md with all deep details moved off the front page."""
    benchmarks = jed.get("benchmarks", {})
    bench_rows = [
        "| Account / Benchmark | Value | Return | vs. Jed ($) |",
        "|---|---:|---:|---:|",
        f"| **Jed's Portfolio** | **${jed['jed_value']:,.2f}** | **{jed['jed_return_pct']:+.2f}%** | — |",
    ]
    for b, bdata in benchmarks.items():
        diff_d = round(jed["jed_value"] - bdata["value"], 2)
        bench_rows.append(
            f"| {b} (Same Deposits) | ${bdata['value']:,.2f} | {bdata['return_pct']:+.2f}% | {_fmt_signed_dollars(diff_d)} |"
        )

    ledger_rows = [
        "| Holding | Shares | Avg Cost | Current | Value | P&L |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for h in jed.get("holdings", []):
        ledger_rows.append(
            f"| **{h['ticker']}** | {h['shares']:.2f} | ${h['avg_cost']:.2f} | ${h['price']:.2f} | "
            f"${h['value']:,.2f} | {_fmt_signed_dollars(h['pnl'])} ({h['pnl_pct']:+.2f}%) |"
        )
    ledger_rows.append(
        f"| **CASH (USD)** | — | $1.00 | $1.00 | ${jed['cash']:,.2f} ({jed['cash_pct']:.1f}%) | — |"
    )
    ledger_rows.append(
        f"| **TOTAL PORTFOLIO** | — | — | — | **${jed['jed_value']:,.2f}** | **{jed['jed_return_pct']:+.2f}%** |"
    )

    log_md = [
        f"- `{entry['date']}` (Day {entry.get('day_number', '?')}) **{entry['action_summary']}** "
        f"*\"{entry.get('jed_line', '')}\"* — {entry.get('research_note', '')}"
        for entry in reversed(jed.get("research_log", []))
    ] or ["- No research runs logged yet."]

    recent_md = []
    for tr in reversed(jed.get("recent_trades", [])):
        mod = f" [`{tr['model']}`]" if tr.get("model") else ""
        why = f" — *{tr['reason']}*" if tr.get("reason") else ""
        recent_md.append(
            f"- `{tr['date']}` **{tr['action']} {tr['ticker']}**: {tr['shares']:.4f} shares @ ${tr['price']:.2f} "
            f"(${tr['amount']:,.2f}){mod}{why}"
        )
    if not recent_md:
        recent_md = ["- No trades logged yet."]

    summary = (matrix or {}).get("summary", {})
    matured_cnt = summary.get("matured_count", 0)
    inflight_cnt = summary.get("in_flight_count", 0)
    grade = jed["grade"]
    grade_status = (
        f"Unlocks on Day {grade.get('unlock_day', 30)} (currently Day {jed['day_number']})."
        if grade.get("pending") or not grade.get("letter")
        else f"**{grade['letter']}** — {grade['note']}"
    )

    return "\n".join([
        "# How Jed vs. The Market Works",
        "",
        f"[← Back to Scoreboard](README.md) · [Live Dashboard]({LIVE_URL}) · "
        f"**Model:** `{model_label}` · **Updated:** `{run_date}`",
        "",
        "## 1. The Rules (Plumber Cashflow & Guardrails)",
        "- **Starting Stake:** $100,000 inheritance on Day 1.",
        f"- **Monthly Contribution:** ${jed.get('monthly_contribution', 2000.0):,.2f}/month deposited on the 1st of each month into Jed and each shadow index.",
        f"- **Total Contributed Since {jed['start_date']}:** ${jed['total_contributed']:,.2f}.",
        f"- **Cash:** No mandatory cash floor—the AI can stay fully invested or hold cash whenever it chooses. Current cash: **${jed['cash']:,.2f} ({jed['cash_pct']:.1f}%)**.",
        "- **1 Batch Per Day Cap:** At most one batch of trades per calendar day. Most days, doing nothing is fine—every research run still writes an entry to `data/jed_log.jsonl`.",
        f"- **Report Card:** {grade_status}",
        "",
        "## 2. The Pipeline (Karpathy Autoresearch)",
        f"`$100k + $2,000/month` → `Dated Fundamentals & SEC Filings` → "
        f"`Karpathy Autoresearch Loop ({winner['strategy_name']})` → "
        "`Decide (Any Stock/ETF/SPY or Hold Cash) & Log Every Run` → `Score vs. SPY`",
        "",
        "Each run follows Karpathy's `autoresearch` loop (`program.md` + `train.py` + locked `src/eval_harness.py`): "
        "the agent proposes a hypothesis, edits the sandboxed strategy module, evaluates it strictly out-of-sample against `SPY` with zero lookahead, "
        "keeps improvements (reverting losers), and logs research notes to `data/research_notes.jsonl` and `data/results.tsv`. "
        "Jed can pick any stock or ETF (including `SPY`) or hold cash, speaking in plumber talk on the front page.",
        "",
        "### Latest Autoresearch Results",
        *[f"- {b}" for b in adjustments],
        "",
        "## 3. Jed's Research Log (Every Run, Trade or Hold)",
        *log_md,
        "",
        "## 4. Full Benchmark Comparison (SPY, QQQ, DIA)",
        *bench_rows,
        "",
        "## 5. Detailed Holdings Ledger (Exact Shares & Cost Basis)",
        *ledger_rows,
        "",
        "## 6. Recent Trade History (Last 15 Trades)",
        *recent_md,
        "",
        "## 7. Prediction Ledger Status",
        f"- **Matured predictions:** {matured_cnt} · **In-flight predictions:** {inflight_cnt}",
        "- Raw receipts: `data/jed_portfolio.json` · `data/jed_log.jsonl` · `data/jed_trades.jsonl` · `data/predictions.jsonl` · `data/accuracy_matrix.json`",
        "",
        "> [!WARNING]",
        f"> **{DISCLAIMER}**",
    ])


def _render_how_it_works_html(
    run_date: str,
    model_label: str,
    winner: dict,
    jed: dict,
    adjustments: list[str],
    matrix: dict,
) -> str:
    """Render docs/how-it-works.html with pipeline SVG, strategy MAE, research log, salary, full benchmarks, and shares."""
    all_chart_svg = render_1y_svg_chart(jed.get("chart_series", {}))
    pipeline_svg = render_bakeoff_svg(winner)

    bench_rows_html = [
        f"<tr><td><strong>Jed's Portfolio</strong></td><td class='num'><b>${jed['jed_value']:,.2f}</b></td>"
        f"<td class='num'><b>{jed['jed_return_pct']:+.2f}%</b></td><td class='num'>&mdash;</td></tr>"
    ]
    for b, bdata in jed.get("benchmarks", {}).items():
        diff_d = round(jed["jed_value"] - bdata["value"], 2)
        bench_rows_html.append(
            f"<tr><td>{html.escape(b)} (Same Deposits)</td><td class='num'>${bdata['value']:,.2f}</td>"
            f"<td class='num'>{bdata['return_pct']:+.2f}%</td><td class='num'>{html.escape(_fmt_signed_dollars(diff_d))}</td></tr>"
        )

    holdings_rows_html = "".join(
        f"<tr><td><b>{html.escape(h['ticker'])}</b></td><td class='num'>{h['shares']:.2f}</td>"
        f"<td class='num'>${h['avg_cost']:.2f}</td><td class='num'>${h['price']:.2f}</td>"
        f"<td class='num'>${h['value']:,.2f}</td><td class='num'>{html.escape(_fmt_signed_dollars(h['pnl']))} ({h['pnl_pct']:+.2f}%)</td></tr>"
        for h in jed.get("holdings", [])
    )
    holdings_rows_html += (
        f"<tr><td><b>CASH (USD)</b></td><td class='num'>&mdash;</td><td class='num'>$1.00</td><td class='num'>$1.00</td>"
        f"<td class='num'>${jed['cash']:,.2f} ({jed['cash_pct']:.1f}%)</td><td class='num'>&mdash;</td></tr>"
        f"<tr style='background:#0d1117;'><td><strong>TOTAL</strong></td><td class='num'>&mdash;</td><td class='num'>&mdash;</td>"
        f"<td class='num'>&mdash;</td><td class='num'><strong>${jed['jed_value']:,.2f}</strong></td>"
        f"<td class='num'><strong>{jed['jed_return_pct']:+.2f}%</strong></td></tr>"
    )

    log_html = "".join(
        f"<li><code>{html.escape(entry['date'])}</code> (Day {entry.get('day_number', '?')}) "
        f"<b>{html.escape(entry['action_summary'])}</b> <em>&ldquo;{html.escape(entry.get('jed_line', ''))}&rdquo;</em>"
        f"<div class='sub' style='margin:2px 0 6px;'>{html.escape(entry.get('research_note', ''))}</div></li>"
        for entry in reversed(jed.get("research_log", []))
    ) or "<li>No research runs logged yet.</li>"

    trades_html = "".join(
        f"<li><code>{html.escape(tr['date'])}</code> <b>{html.escape(tr['action'])} {html.escape(tr['ticker'])}</b>: "
        f"{tr['shares']:.4f} shares @ ${tr['price']:.2f} (<b>${tr['amount']:,.2f}</b>)"
        f"{' <code>' + html.escape(tr['model']) + '</code>' if tr.get('model') else ''}"
        f"{'<div class=\"sub\" style=\"margin:2px 0 6px;\">' + html.escape(tr['reason']) + '</div>' if tr.get('reason') else ''}</li>"
        for tr in reversed(jed.get("recent_trades", []))
    ) or "<li>No trades logged yet.</li>"

    adj_html = "".join(f"<li>{html.escape(b).replace('**', '')}</li>" for b in adjustments)
    summary = (matrix or {}).get("summary", {})
    grade = jed["grade"]
    grade_text = (
        f"Unlocks on Day {grade.get('unlock_day', 30)} (Day {jed['day_number']} of {grade.get('unlock_day', 30)})"
        if grade.get("pending") or not grade.get("letter")
        else f"{grade['letter']} — {grade['note']}"
    )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>How It Works &middot; {html.escape(HERO_TITLE)}</title>
<style>
  :root {{ --bg:#0d1117; --card:#161b22; --text:#e6edf3; --muted:#8b949e; --border:#30363d; --accent:#3fb950; }}
  body {{ font-family:-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background:var(--bg); color:var(--text); margin:0; padding:24px; font-size:13.5px; line-height:1.5; }}
  .wrap {{ max-width:940px; margin:0 auto; }}
  .topbar {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:16px; font-size:13px; }}
  a {{ color:#58a6ff; text-decoration:none; }}
  a:hover {{ text-decoration:underline; }}
  .panel {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:18px; margin-bottom:16px; }}
  h1 {{ margin:0 0 8px; font-size:22px; color:var(--accent); }}
  h2 {{ margin:0 0 10px; font-size:15.5px; color:var(--accent); }}
  .stats {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(170px, 1fr)); gap:10px; margin:12px 0; }}
  .stats div {{ background:#0d1117; border:1px solid var(--border); border-radius:6px; padding:10px 12px; }}
  .stats span {{ display:block; font-size:10.5px; text-transform:uppercase; color:var(--muted); }}
  .stats b {{ font-size:15px; }}
  table {{ width:100%; border-collapse:collapse; font-size:12.5px; margin-top:10px; }}
  th, td {{ padding:8px 10px; border-bottom:1px solid var(--border); text-align:left; }}
  th {{ background:#0d1117; font-size:11px; text-transform:uppercase; color:var(--muted); }}
  th.num, td.num {{ text-align:right; font-variant-numeric:tabular-nums; }}
  .sub {{ font-size:11.5px; color:var(--muted); }}
  ul {{ margin:6px 0 8px; padding-left:18px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <a href="index.html">&larr; Back to Scoreboard</a>
    <span class="sub">Day {jed['day_number']} &middot; Updated {html.escape(run_date)} &middot; Model: <code>{html.escape(model_label)}</code></span>
  </div>

  <div class="panel">
    <h1>How Jed vs. The Market Works</h1>
    <p style="margin:0 0 10px; color:var(--muted);">{html.escape(HERO_PITCH)}</p>
    <div class="stats">
      <div><span>Monthly Income Deposit</span><b>${jed.get('monthly_contribution', 2000.0):,.0f}/mo</b></div>
      <div><span>Deposit Schedule</span><b>1st of each month</b></div>
      <div><span>Total Contributed</span><b>${jed['total_contributed']:,.2f}</b></div>
      <div><span>Cash Held (Optional)</span><b>${jed['cash']:,.2f} ({jed['cash_pct']:.1f}%)</b></div>
    </div>
    <div class="sub">Report Card: {html.escape(grade_text)} &middot; Alerts fire only on trades, SPY lead changes, or the weekly recap.</div>
  </div>

  <div class="panel">
    <h2>Karpathy Autoresearch Pipeline</h2>
    <p class="sub" style="margin:0 0 10px;">Each run proposes a hypothesis in <code>train.py</code>, evaluates it strictly out-of-sample against <code>SPY</code> in <code>src/eval_harness.py</code> (keeping winners, reverting losers), and logs research notes. Jed can pick any stock or ETF (including <code>SPY</code>) or hold cash.</p>
    {pipeline_svg}
    <ul style="margin-top:12px;">{adj_html}</ul>
  </div>

  <div class="panel">
    <h2>Jed's Research Log (Every Run)</h2>
    <ul>{log_html}</ul>
  </div>

  <div class="panel">
    <h2>All Benchmarks (SPY, QQQ, DIA) &mdash; Since {html.escape(jed['start_date'])}</h2>
    {all_chart_svg}
    <table>
      <thead><tr><th>Account / Index</th><th class="num">Value</th><th class="num">Return</th><th class="num">vs. Jed ($)</th></tr></thead>
      <tbody>{''.join(bench_rows_html)}</tbody>
    </table>
  </div>

  <div class="panel">
    <h2>Detailed Holdings Ledger (Shares &amp; Avg Cost)</h2>
    <table>
      <thead><tr><th>Holding</th><th class="num">Shares</th><th class="num">Avg Cost</th><th class="num">Current</th><th class="num">Value</th><th class="num">P&amp;L</th></tr></thead>
      <tbody>{holdings_rows_html}</tbody>
    </table>
  </div>

  <div class="panel">
    <h2>Recent Trade History (Last 15)</h2>
    <ul>{trades_html}</ul>
    <div class="sub">Prediction Ledger: {summary.get('matured_count', 0)} matured &middot; {summary.get('in_flight_count', 0)} in-flight &middot; <a href="{RELEASES_URL}">GitHub Releases</a></div>
  </div>
</div>
</body>
</html>
"""


def render_all(
    root: Path,
    run_date: str,
    model_label: str,
    winner: dict,
    items: list[dict],
    matrix: dict,
    jed: dict,
) -> tuple[Path, Path, Path]:
    """Write 5-second scoreboard (README.md, out/digest.md, docs/index.html), How It Works, weekly recap, and PDF."""
    out_dir = root / "out"
    docs_dir = root / "docs"
    out_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)

    j = _normalize_jed_view(jed, run_date)
    adjustments = load_bakeoff_adjustments(root / "data")

    day_num = j["day_number"]
    jed_val = float(j["jed_value"])
    spy_val = float(j["spy_value"])
    spy_diff = float(j["spy_diff_dollars"])
    lead_headline = _format_lead_headline(spy_diff, whole=True)
    squares_strip = "".join(sq["emoji"] for sq in j["daily_squares"])
    streak_label = j["streak"]["label"]
    today_trades = j["today_trades"]
    grade = j["grade"]

    # Front-page holdings (simple: ticker, value, dollar gain/loss — no share counts or avg cost)
    front_holdings_md = [
        "| Position | Value | Gain / Loss |",
        "|---|---:|---:|",
    ]
    for h in j.get("holdings", []):
        front_holdings_md.append(
            f"| **{h['ticker']}** | ${h['value']:,.0f} | {_fmt_signed_dollars(h['pnl'], whole=True)} |"
        )
    front_holdings_md.append(f"| **Cash** | ${j['cash']:,.0f} | {j['cash_pct']:.0f}% cash |")
    front_holdings_md.append(
        f"| **Total** | **${jed_val:,.0f}** | **{_fmt_signed_dollars(jed_val - j['total_contributed'], whole=True)}** |"
    )

    # Front-page research log + autoresearch findings + analyst notes behind a tap (<details>)
    analyst_md_lines = [f"- **Research Log ({run_date}):** {j['research_note']}"]
    notes_path = root / "data" / "research_notes.jsonl"
    if notes_path.exists():
        raw_notes = [json.loads(l) for l in notes_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if raw_notes:
            latest_ar = raw_notes[-1]
            analyst_md_lines.append(
                f"- **Autoresearch ({latest_ar.get('status', 'run').upper()}):** {latest_ar.get('research_note', '')}"
            )
    for tr in today_trades:
        analyst_md_lines.append(
            f"- **{tr['action']} {tr['ticker']}** (${tr['amount']:,.0f} @ ${tr['price']:.2f}) — {tr.get('reason') or 'Tested strategy pick.'}"
        )

    md_lines = [
        f"# ⚡ JED vs. THE MARKET · Day {day_num}",
        "",
        f"> 🔧 **Jed ${jed_val:,.0f}** · SPY ${spy_val:,.0f} · **{lead_headline}**",
        f"> {j['today_summary']} *\"{j['jed_line']}\"*",
        f"> {squares_strip} **{streak_label}** *(one square per day: beat SPY or not)*",
        "",
        f"**Live Scoreboard:** {LIVE_URL} · [How It Works](HOW_IT_WORKS.md) · **Updated:** `{run_date}`",
        "",
        "<details>",
        "<summary>Tap for today's research log &amp; analyst reasoning</summary>",
        "",
        *analyst_md_lines,
        "",
        "</details>",
        "",
        "## Jed's Toolbox",
        *front_holdings_md,
        "",
    ]

    if not grade.get("pending") and grade.get("letter"):
        md_lines.extend([
            f"## Jed's Grade: **{grade['letter']}**",
            f"{grade['note']}",
            "",
        ])

    md_lines.extend([
        "> [!NOTE]",
        f"> {HERO_PITCH} **{DISCLAIMER}**",
        "",
        "More: [How It Works (rules, autoresearch, research log, exact shares & history)](HOW_IT_WORKS.md) · "
        "`data/jed_portfolio.json` · `data/jed_log.jsonl` · `data/jed_trades.jsonl` · "
        f"[GitHub Releases]({RELEASES_URL})",
    ])

    shared_body = "\n".join(md_lines)
    (root / "README.md").write_text(shared_body + "\n", encoding="utf-8")
    digest_md_path = out_dir / "digest.md"
    digest_md_path.write_text(shared_body + "\n", encoding="utf-8")

    # Write HOW_IT_WORKS.md + docs/how-it-works.html + out/weekly_recap.md
    how_md = _render_how_it_works_md(run_date, model_label, winner, j, adjustments, matrix)
    (root / "HOW_IT_WORKS.md").write_text(how_md + "\n", encoding="utf-8")
    how_html = _render_how_it_works_html(run_date, model_label, winner, j, adjustments, matrix)
    (docs_dir / "how-it-works.html").write_text(how_html, encoding="utf-8")
    render_weekly_recap(out_dir, run_date, j)

    # Front-page HTML (docs/index.html)
    lead_cls = "lead-up" if spy_diff > 0.01 else ("lead-down" if spy_diff < -0.01 else "lead-flat")
    squares_html = "".join(
        f"<span class='sq sq-{sq['result'].lower()}' title='{html.escape(sq['date'])}: {html.escape(_format_lead_headline(sq['diff_dollars'], whole=True))}'>{sq['emoji']}</span>"
        for sq in j["daily_squares"]
    )
    spy_chart_svg = render_1y_svg_chart(j.get("chart_series", {}), include_keys=["JED", "SPY"])

    analyst_items_html = [
        f"<li><b>Research Log ({html.escape(run_date)})</b>"
        f"<div class='sub'>{html.escape(j['research_note'])}</div></li>"
    ]
    for tr in today_trades:
        analyst_items_html.append(
            f"<li><b>{html.escape(tr['action'])} {html.escape(tr['ticker'])}</b> "
            f"(${tr['amount']:,.0f} @ ${tr['price']:.2f})"
            f"<div class='sub'>{html.escape(tr.get('reason') or 'Tested strategy pick.')}</div></li>"
        )
    analyst_html = "".join(analyst_items_html)

    front_holdings_html = "".join(
        f"<tr><td><b>{html.escape(h['ticker'])}</b></td>"
        f"<td class='num'>${h['value']:,.0f}</td>"
        f"<td class='num {'pos' if h['pnl'] >= 0 else 'neg'}'>{html.escape(_fmt_signed_dollars(h['pnl'], whole=True))}</td></tr>"
        for h in j.get("holdings", [])
    )
    front_holdings_html += (
        f"<tr><td><b>Cash</b></td><td class='num'>${j['cash']:,.0f}</td>"
        f"<td class='num sub'>{j['cash_pct']:.0f}% cash</td></tr>"
        f"<tr class='total-row'><td><strong>Total</strong></td><td class='num'><strong>${jed_val:,.0f}</strong></td>"
        f"<td class='num'><strong>{html.escape(_fmt_signed_dollars(jed_val - j['total_contributed'], whole=True))}</strong></td></tr>"
    )

    other_bench_html = ""
    extra_rows = []
    for b in ["QQQ", "DIA"]:
        bdata = j.get("benchmarks", {}).get(b)
        if bdata:
            diff_d = round(jed_val - bdata["value"], 2)
            extra_rows.append(
                f"<tr><td>{html.escape(b)}</td><td class='num'>${bdata['value']:,.0f}</td>"
                f"<td class='num'>{html.escape(_fmt_signed_dollars(diff_d, whole=True))}</td></tr>"
            )
    if extra_rows:
        other_bench_html = (
            "<details class='tuck'><summary>Other indexes (QQQ, DIA)</summary>"
            "<table><thead><tr><th>Index</th><th class='num'>Value</th><th class='num'>Jed vs. Index</th></tr></thead>"
            f"<tbody>{''.join(extra_rows)}</tbody></table></details>"
        )

    grade_html = ""
    if not grade.get("pending") and grade.get("letter"):
        grade_html = (
            f"<div class='panel grade-box'>"
            f"<div class='grade-letter'>{html.escape(grade['letter'])}</div>"
            f"<div><h2 style='margin:0 0 4px;'>Jed's Report Card</h2>"
            f"<div>{html.escape(grade['note'])}</div></div></div>"
        )

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{html.escape(HERO_TITLE)} &middot; Day {day_num}</title>
<style>
  @page {{ size: letter; margin: 0.5in; }}
  :root {{ --bg:#0d1117; --card:#161b22; --text:#e6edf3; --muted:#8b949e; --border:#30363d; --accent:#3fb950; --danger:#f85149; --blue:#58a6ff; }}
  body {{ font-family:-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background:var(--bg); color:var(--text); margin:0; padding:24px; font-size:14px; line-height:1.45; }}
  .wrap {{ max-width:760px; margin:0 auto; }}
  a {{ color:var(--blue); text-decoration:none; }}
  a:hover {{ text-decoration:underline; }}
  .scoreboard {{ background:linear-gradient(135deg, #121c18 0%, #161b22 65%); border:1px solid var(--accent); border-radius:14px; padding:22px; margin-bottom:16px; }}
  .kicker {{ display:flex; justify-content:space-between; align-items:center; font-size:12px; font-weight:700; letter-spacing:0.06em; text-transform:uppercase; color:var(--accent); margin-bottom:10px; }}
  .score-line {{ display:flex; align-items:baseline; flex-wrap:wrap; gap:12px; margin:6px 0 12px; }}
  .jed-num {{ font-size:30px; font-weight:800; letter-spacing:-0.02em; }}
  .spy-num {{ font-size:18px; color:var(--muted); font-weight:600; }}
  .lead-pill {{ font-size:15px; font-weight:800; padding:4px 10px; border-radius:999px; }}
  .lead-up {{ background:#122e1c; color:#3fb950; border:1px solid #2ea043; }}
  .lead-down {{ background:#2d1517; color:#f85149; border:1px solid #da3633; }}
  .lead-flat {{ background:#21262d; color:#e6edf3; border:1px solid #30363d; }}
  .voice {{ font-size:15.5px; margin:8px 0 14px; color:#f0f6fc; }}
  .voice em {{ color:#d2f4da; font-style:italic; }}
  .streak-row {{ display:flex; align-items:center; flex-wrap:wrap; gap:8px; font-size:13px; color:var(--muted); }}
  .squares {{ display:inline-flex; gap:3px; font-size:16px; line-height:1; }}
  .streak-text {{ font-weight:700; color:var(--text); }}
  .panel {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:18px; margin-bottom:16px; }}
  h2 {{ margin:0 0 10px; font-size:15px; color:var(--accent); }}
  table {{ width:100%; border-collapse:collapse; font-size:13.5px; }}
  th, td {{ padding:9px 10px; border-bottom:1px solid var(--border); text-align:left; }}
  th {{ font-size:11px; text-transform:uppercase; color:var(--muted); }}
  th.num, td.num {{ text-align:right; font-variant-numeric:tabular-nums; }}
  .total-row {{ background:#0d1117; }}
  .pos {{ color:var(--accent); font-weight:600; }}
  .neg {{ color:var(--danger); font-weight:600; }}
  .sub {{ font-size:12px; color:var(--muted); }}
  details {{ margin-top:10px; background:#0d1117; border:1px solid var(--border); border-radius:8px; padding:10px 12px; }}
  summary {{ cursor:pointer; font-weight:600; color:var(--blue); font-size:13px; }}
  details ul {{ margin:8px 0 2px; padding-left:18px; }}
  details li {{ margin-bottom:6px; }}
  .tuck table {{ margin-top:8px; }}
  .grade-box {{ display:flex; align-items:center; gap:16px; border-left:5px solid var(--accent); }}
  .grade-letter {{ font-size:38px; font-weight:800; color:var(--accent); min-width:52px; text-align:center; background:#12261e; border:1px solid var(--accent); border-radius:10px; padding:6px 12px; }}
  .footer {{ text-align:center; font-size:12px; color:var(--muted); margin-top:14px; line-height:1.6; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="scoreboard">
    <div class="kicker">
      <span>&#9889; JED vs. THE MARKET &middot; DAY {day_num}</span>
      <a href="how-it-works.html">How it works &rarr;</a>
    </div>
    <div class="score-line">
      <span class="jed-num">&#128295; Jed ${jed_val:,.0f}</span>
      <span class="spy-num">&middot; SPY ${spy_val:,.0f}</span>
      <span class="lead-pill {lead_cls}">{html.escape(lead_headline)}</span>
    </div>
    <div class="voice">
      {html.escape(j['today_summary'])} <em>&ldquo;{html.escape(j['jed_line'])}&rdquo;</em>
    </div>
    <div class="streak-row">
      <span class="squares">{squares_html}</span>
      <span class="streak-text">{html.escape(streak_label)}</span>
      <span>&middot; one square per day: beat SPY or not</span>
    </div>
    <details>
      <summary>Tap for today's research log &amp; analyst reasoning</summary>
      <ul>{analyst_html}</ul>
    </details>
  </div>

  <div class="panel">
    <h2>Jed vs. SPY &middot; Since {html.escape(j['start_date'])}</h2>
    {spy_chart_svg}
    {other_bench_html}
  </div>

  <div class="panel">
    <h2>Jed's Toolbox</h2>
    <table>
      <thead><tr><th>Position</th><th class="num">Value</th><th class="num">Gain / Loss</th></tr></thead>
      <tbody>{front_holdings_html}</tbody>
    </table>
    <div class="sub" style="margin-top:8px;">Exact share counts, average cost, plumber wage math, and full research log live on <a href="how-it-works.html">How it works</a>.</div>
  </div>

  {grade_html}

  <div class="footer">
    Updated {html.escape(run_date)} &middot; <a href="how-it-works.html">How it works</a> &middot;
    <a href="{RELEASES_URL}">Releases</a><br/>
    {html.escape(DISCLAIMER)}
  </div>
</div>
</body>
</html>
"""
    html_path = docs_dir / "index.html"
    html_path.write_text(html_doc, encoding="utf-8")

    pdf_path = out_dir / "digest.pdf"
    chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    if Path(chrome).exists():
        subprocess.run(
            [chrome, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf_path}", html_path.as_uri()],
            check=True,
            capture_output=True,
        )
    return digest_md_path, html_path, pdf_path

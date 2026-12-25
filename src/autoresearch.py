"""Dated tear-sheet synthesis, quantitative baseline targets, and reasoning validation."""

from __future__ import annotations

import datetime as dt
import json
import re

from src.llm import call_llm, extract_json

_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")
_DISCOUNT_RE = re.compile(
    r"(\d+(?:\.\d+)?)(?:\s*[-–to]+\s*(\d+(?:\.\d+)?))?\s*%\s*"
    r"(?:discount|undervalued|margin of safety|below intrinsic|below fair)",
    re.IGNORECASE,
)
_UPSIDE_RE = re.compile(
    r"(\d+(?:\.\d+)?)(?:\s*[-–to]+\s*(\d+(?:\.\d+)?))?\s*%\s*(?:upside|3y upside|3-year upside)",
    re.IGNORECASE,
)


def compute_quant_baselines(
    bundle: dict,
    winner: dict,
    horizons_days: dict[str, int],
) -> dict[str, dict[str, float]]:
    """Compute quantitative baseline price targets for each horizon."""
    strat = winner["strategy"]
    price = float(bundle.get("price") or 0.0)
    hist = bundle.get("history")
    if hist is not None and not hist.empty:
        fair_anchor = float(hist["Close"].tail(252).mean())
    else:
        fair_anchor = price

    quant_baselines: dict[str, dict[str, float]] = {}
    for label, days in horizons_days.items():
        t_yr = days / 365.0
        reversion = (fair_anchor - price) * strat["mean_reversion_weight"]
        p_est = max(0.01, price * ((1.0 + strat["annual_growth_bias"]) ** t_yr) + reversion * min(t_yr, 1.0))
        band = strat["band_width_pct"] * (t_yr ** 0.5)
        lo = max(0.01, p_est * (1.0 - band))
        hi = p_est * (1.0 + band)
        upside_pct = ((p_est - price) / price * 100.0) if price > 0 else 0.0
        quant_baselines[label] = {
            "mid": round(p_est, 2),
            "low": round(lo, 2),
            "high": round(hi, 2),
            "upside_pct": round(upside_pct, 1),
        }
    return quant_baselines


def validate_reasoning_text(
    text: str,
    as_of_date: str,
    computed_upsides_pct: dict[str, float] | None = None,
    allowed_years: set[int] | None = None,
) -> list[str]:
    """Validate LLM text for stale dates and discount-vs-upside mathematical contradictions."""
    issues: list[str] = []
    if not text:
        return issues

    run_year = dt.date.fromisoformat(as_of_date).year
    valid_years = {run_year - 1, run_year, run_year + 1, run_year + 2, run_year + 3}
    if allowed_years:
        valid_years |= allowed_years

    for match in _YEAR_RE.finditer(text):
        yr = int(match.group(1))
        if yr < run_year - 1 and yr not in valid_years:
            issues.append(f"stale_year:{yr} (as-of date is {as_of_date})")

    upsides = computed_upsides_pct or {}
    if upsides:
        max_upside = max(upsides.values())
        all_upsides = list(upsides.values())

        for match in _DISCOUNT_RE.finditer(text):
            lo_val = float(match.group(1))
            hi_val = float(match.group(2)) if match.group(2) else lo_val
            claimed = (lo_val + hi_val) / 2.0
            # Reject large claimed discounts that contradict actual model upside
            if claimed > max(max_upside, 0.0) + 12.0:
                issues.append(
                    f"discount_contradiction:claimed ~{claimed:.0f}% discount vs {max_upside:.1f}% max model upside"
                )

        for match in _UPSIDE_RE.finditer(text):
            lo_val = float(match.group(1))
            hi_val = float(match.group(2)) if match.group(2) else lo_val
            claimed = (lo_val + hi_val) / 2.0
            if not any(abs(claimed - actual) <= 6.0 for actual in all_upsides):
                issues.append(
                    f"upside_mismatch:claimed {claimed:.1f}% upside vs model upsides {[round(u, 1) for u in all_upsides]}"
                )

    return issues


def _fmt_big_num(val: float | None) -> str:
    if val is None:
        return "N/A"
    abs_v = abs(float(val))
    sign = "-" if float(val) < 0 else ""
    if abs_v >= 1e12:
        return f"{sign}${abs_v / 1e12:.2f}T"
    if abs_v >= 1e9:
        return f"{sign}${abs_v / 1e9:.2f}B"
    if abs_v >= 1e6:
        return f"{sign}${abs_v / 1e6:.1f}M"
    return f"{sign}${abs_v:,.2f}"


def _format_dated_filings(filings: list[dict] | None) -> tuple[str, set[int]]:
    if not filings:
        return "None fetched", set()
    parts = []
    years: set[int] = set()
    for f in filings[:4]:
        form = f.get("form", "Filing")
        fdate = str(f.get("date", ""))
        parts.append(f"{form} ({fdate})")
        if len(fdate) >= 4 and fdate[:4].isdigit():
            years.add(int(fdate[:4]))
    return ", ".join(parts), years


def _deterministic_tear_sheet(
    bundle: dict,
    winner: dict,
    quant_baselines: dict[str, dict[str, float]],
    as_of_date: str,
) -> dict:
    """Fact-checked deterministic tear-sheet fallback grounded strictly in dated fundamentals and tested targets."""
    ticker = bundle["ticker"]
    price = float(bundle.get("price") or 0.0)
    qb_3y = quant_baselines.get("3y") or next(iter(quant_baselines.values()))
    upside_3y = qb_3y["upside_pct"]
    fwd_pe = bundle.get("fwd_pe")
    ev_ebitda = bundle.get("ev_ebitda")
    pe_txt = f"{float(fwd_pe):.1f}x fwd P/E" if fwd_pe is not None else "fwd P/E N/A"
    ev_txt = f"{float(ev_ebitda):.1f}x EV/EBITDA" if ev_ebitda is not None else "EV/EBITDA N/A"
    fcf_txt = _fmt_big_num(bundle.get("fcf"))
    cash_txt = _fmt_big_num(bundle.get("total_cash"))
    debt_txt = _fmt_big_num(bundle.get("total_debt"))
    sector = bundle.get("sector") or "its sector"

    return {
        "as_of_date": as_of_date,
        "moat": f"{bundle.get('name', ticker)} operates in {sector} with scale advantages backed by {fcf_txt} in free cash flow.",
        "valuation": (
            f"As of {as_of_date}, {ticker} trades at ${price:.2f} ({pe_txt}, {ev_txt}) "
            f"with a {winner['strategy_name']} 3Y target of ${qb_3y['mid']:.2f} ({upside_3y:+.1f}% upside)."
        ),
        "balance_sheet": f"Holds {cash_txt} in cash against {debt_txt} in total debt.",
        "long_term_thesis": (
            f"Tested {winner['strategy_name']} model projects ${qb_3y['mid']:.2f} over 3 years "
            f"({upside_3y:+.1f}% from ${price:.2f}); main risk is valuation compression or slowing cash flow."
        ),
        "predictions": {
            h: {
                "price": qb["mid"],
                "low": qb["low"],
                "high": qb["high"],
                "quant_price": qb["mid"],
                "rationale": f"Tested {winner['strategy_name']} baseline ({qb['upside_pct']:+.1f}% vs ${price:.2f} on {as_of_date}).",
            }
            for h, qb in quant_baselines.items()
        },
    }


def generate_tear_sheet_and_predictions(
    bundle: dict,
    winner: dict,
    horizons_days: dict[str, int],
    llm_cfg: dict,
    as_of_date: str | None = None,
) -> dict:
    """Produce a dated tear-sheet and tested strategy forecasts (rejecting stale/contradictory LLM claims)."""
    as_of = as_of_date or dt.date.today().isoformat()
    strat = winner["strategy"]
    price = float(bundle.get("price") or 0.0)
    quant_baselines = compute_quant_baselines(bundle, winner, horizons_days)
    computed_upsides = {h: qb["upside_pct"] for h, qb in quant_baselines.items()}
    filings_txt, filing_years = _format_dated_filings(bundle.get("filings"))
    target_3y = quant_baselines.get("3y", next(iter(quant_baselines.values())))

    base_prompt = f"""You are a concise, plain-English value investing analyst. Zero fluff.
As-of Date: {as_of}
Active Strategy: {strat['name']} ({strat['prompt_focus']})

Dated Facts for {bundle['name']} ({bundle['ticker']}) as of {as_of}:
- Current Price: ${price:.2f} | 52W Range: {bundle.get('low_52w')} - {bundle.get('high_52w')}
- Market Cap: {_fmt_big_num(bundle.get('market_cap'))} | EV/EBITDA: {bundle.get('ev_ebitda')} | Fwd P/E: {bundle.get('fwd_pe')}
- Free Cash Flow: {_fmt_big_num(bundle.get('fcf'))} | Total Debt: {_fmt_big_num(bundle.get('total_debt'))} | Total Cash: {_fmt_big_num(bundle.get('total_cash'))}
- Dividend Yield: {bundle.get('div_yield')} | Operating Margin: {bundle.get('op_margin')} | ROE: {bundle.get('roe')}
- Recent SEC Filings: {filings_txt}
- Business: {str(bundle.get('summary', ''))[:500]}

Tested Quantitative Targets (these drive trading decisions):
{json.dumps(quant_baselines)}
Computed 3Y Target: ${target_3y['mid']:.2f} ({target_3y['upside_pct']:+.1f}% vs current ${price:.2f})

Strict Rules:
1. Today is {as_of}. Do NOT mention outdated years or quarters (like 2023 or 2024) unless explicitly in the SEC filings above.
2. Every percentage or dollar claim MUST match the numbers above. Do NOT claim a 30-40% discount if the 3Y upside is {target_3y['upside_pct']:+.1f}%.
3. Keep every sentence strictly about {bundle['ticker']}.

Return ONLY valid JSON with this exact schema (1 punchy sentence per text field):
{{
  "moat": "1 sharp sentence on the business moat",
  "valuation": "1 sharp sentence on the price tag & margin of safety consistent with {target_3y['upside_pct']:+.1f}% 3Y upside",
  "balance_sheet": "1 sharp sentence on debt & cash flow",
  "long_term_thesis": "1 sharp sentence on the 3-year bet & biggest risk",
  "predictions": {{
    "3m": {{"price": <number>, "low": <number>, "high": <number>, "rationale": "<short 1-line reason as of {as_of}>"}},
    "6m": {{"price": <number>, "low": <number>, "high": <number>, "rationale": "<short 1-line reason as of {as_of}>"}},
    "12m": {{"price": <number>, "low": <number>, "high": <number>, "rationale": "<short 1-line reason as of {as_of}>"}},
    "3y": {{"price": <number>, "low": <number>, "high": <number>, "rationale": "<short 1-line reason as of {as_of}>"}}
  }}
}}"""

    prompt = base_prompt
    for attempt in range(2):
        try:
            raw = call_llm(prompt, llm_cfg)
            parsed = extract_json(raw)
            preds_raw = parsed.get("predictions", {})

            text_fields = {
                "moat": str(parsed.get("moat", "")).strip(),
                "valuation": str(parsed.get("valuation", "")).strip(),
                "balance_sheet": str(parsed.get("balance_sheet", "")).strip(),
                "long_term_thesis": str(parsed.get("long_term_thesis", "")).strip(),
            }

            issues: list[str] = []
            for field_name, val in text_fields.items():
                field_issues = validate_reasoning_text(val, as_of, computed_upsides, filing_years)
                issues.extend(f"{field_name}:{iss}" for iss in field_issues)

            clean_preds: dict[str, dict] = {}
            for h in horizons_days:
                qb = quant_baselines[h]
                item = preds_raw.get(h, {}) if isinstance(preds_raw, dict) else {}
                rationale = str(item.get("rationale", "")).strip()
                rat_issues = validate_reasoning_text(rationale, as_of, computed_upsides, filing_years)
                if rat_issues:
                    issues.extend(f"rationale_{h}:{iss}" for iss in rat_issues)

                # Capture optional LLM estimate for ledger tracking, but ALWAYS use tested quant targets for trades
                llm_price = None
                try:
                    lp = round(float(item["price"]), 2)
                    llo = round(float(item.get("low", qb["low"])), 2)
                    lhi = round(float(item.get("high", qb["high"])), 2)
                    if lp > 0 and llo <= lp <= lhi:
                        llm_price = lp
                    else:
                        issues.append(f"invalid_range_{h}:low={llo},price={lp},high={lhi}")
                except (KeyError, TypeError, ValueError):
                    pass

                entry = {
                    "price": qb["mid"],
                    "low": qb["low"],
                    "high": qb["high"],
                    "quant_price": qb["mid"],
                    "rationale": rationale or f"Tested {strat['name']} baseline ({qb['upside_pct']:+.1f}% vs ${price:.2f}).",
                }
                if llm_price is not None:
                    entry["llm_price"] = llm_price
                clean_preds[h] = entry

            if issues and attempt == 0:
                prompt = (
                    f"{base_prompt}\n\n"
                    f"Your previous draft was rejected for these contradictions/stale facts: {', '.join(issues)}. "
                    f"Fix every violation and return ONLY valid JSON."
                )
                continue
            if issues:
                # Second attempt still failed validation -> use clean deterministic fallback
                return _deterministic_tear_sheet(bundle, winner, quant_baselines, as_of)

            return {
                "as_of_date": as_of,
                **text_fields,
                "predictions": clean_preds,
            }
        except Exception:
            break

    return _deterministic_tear_sheet(bundle, winner, quant_baselines, as_of)

"""Market fundamentals, historical prices, and SEC EDGAR filings fetcher."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import pandas as pd
import yfinance as yf


def fetch_ticker_bundle(ticker: str, sec_user_agent: str, data_dir: Path) -> dict:
    """Fetch fundamentals, 2y price history, and SEC EDGAR filings for a ticker."""
    t = yf.Ticker(ticker)
    info = t.info or {}
    hist = t.history(period="2y", auto_adjust=True)
    if hist is not None and not hist.empty:
        hist = hist.reset_index()
        hist["Date"] = pd.to_datetime(hist["Date"]).dt.tz_localize(None)
    else:
        hist = pd.DataFrame(columns=["Date", "Close", "Volume"])

    # Save raw fundamentals snapshot
    fund_dir = data_dir / "fundamentals"
    fund_dir.mkdir(parents=True, exist_ok=True)
    (fund_dir / f"{ticker}.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")

    filings = []
    cik = None
    try:
        cik, filings = fetch_sec_filings(ticker, sec_user_agent)
    except Exception:
        pass

    price = info.get("currentPrice") or info.get("regularMarketPrice")
    if price is None and not hist.empty:
        price = float(hist["Close"].iloc[-1])

    return {
        "ticker": ticker.upper(),
        "name": info.get("shortName") or info.get("longName") or ticker.upper(),
        "sector": info.get("sector", "N/A"),
        "industry": info.get("industry", "N/A"),
        "price": float(price) if price is not None else None,
        "low_52w": info.get("fiftyTwoWeekLow"),
        "high_52w": info.get("fiftyTwoWeekHigh"),
        "market_cap": info.get("marketCap"),
        "ev": info.get("enterpriseValue"),
        "fwd_pe": info.get("forwardPE"),
        "ev_ebitda": info.get("enterpriseToEbitda"),
        "pb": info.get("priceToBook"),
        "div_yield": info.get("dividendYield"),
        "payout_ratio": info.get("payoutRatio"),
        "fcf": info.get("freeCashflow"),
        "op_margin": info.get("operatingMargins"),
        "roe": info.get("returnOnEquity"),
        "total_cash": info.get("totalCash"),
        "total_debt": info.get("totalDebt"),
        "de_ratio": info.get("debtToEquity"),
        "summary": info.get("longBusinessSummary", ""),
        "cik": cik,
        "filings": filings,
        "history": hist,
    }


def fetch_sec_filings(ticker: str, user_agent: str) -> tuple[str | None, list[dict]]:
    """Query SEC EDGAR public submissions JSON for latest 10-K/10-Q/8-K links."""
    headers = {"User-Agent": user_agent}
    req = urllib.request.Request("https://www.sec.gov/files/company_tickers.json", headers=headers)
    cik = None
    with urllib.request.urlopen(req, timeout=20) as resp:
        mapping = json.loads(resp.read().decode("utf-8"))
        for item in mapping.values():
            if str(item.get("ticker", "")).upper() == ticker.upper():
                cik = str(item["cik_str"]).zfill(10)
                break
    if not cik:
        return None, []

    sub_req = urllib.request.Request(f"https://data.sec.gov/submissions/CIK{cik}.json", headers=headers)
    with urllib.request.urlopen(sub_req, timeout=20) as resp:
        sub = json.loads(resp.read().decode("utf-8"))

    recent = sub.get("filings", {}).get("recent", {})
    filings = []
    for form, fdate, acc, doc in zip(
        recent.get("form", []),
        recent.get("filingDate", []),
        recent.get("accessionNumber", []),
        recent.get("primaryDocument", []),
    ):
        if form in {"10-K", "10-Q", "8-K"}:
            acc_nodash = acc.replace("-", "")
            filings.append({
                "form": form,
                "date": fdate,
                "url": f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc_nodash}/{doc}",
            })
            if len([f for f in filings if f["form"] in {"10-K", "10-Q"}]) >= 3 and len(filings) >= 5:
                break
    return cik, filings

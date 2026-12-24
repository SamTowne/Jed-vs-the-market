import json
from unittest.mock import MagicMock, patch

import pandas as pd

from src.data_fetch import fetch_sec_filings, fetch_ticker_bundle


def test_fetch_sec_filings_parses_recent(tmp_path):
    tickers_payload = {"0": {"cik_str": 1051470, "ticker": "CCI", "title": "Crown Castle"}}
    sub_payload = {
        "filings": {
            "recent": {
                "form": ["10-Q", "8-K", "10-K"],
                "filingDate": ["2026-11-04", "2026-10-21", "2026-02-20"],
                "accessionNumber": ["0001051470-26-000090", "0001051470-26-000085", "0001051470-26-000010"],
                "primaryDocument": ["cci-10q.htm", "cci-8k.htm", "cci-10k.htm"],
            }
        }
    }
    resp1 = MagicMock()
    resp1.read.return_value = json.dumps(tickers_payload).encode("utf-8")
    resp1.__enter__.return_value = resp1

    resp2 = MagicMock()
    resp2.read.return_value = json.dumps(sub_payload).encode("utf-8")
    resp2.__enter__.return_value = resp2

    with patch("urllib.request.urlopen", side_effect=[resp1, resp2]):
        cik, filings = fetch_sec_filings("CCI", "TestAgent/1.0")

    assert cik == "0001051470"
    assert len(filings) == 3
    assert filings[0]["form"] == "10-Q"
    assert "000105147026000090/cci-10q.htm" in filings[0]["url"]


def test_fetch_ticker_bundle_saves_fundamentals(tmp_path):
    hist_df = pd.DataFrame({"Date": pd.date_range("2025-01-01", periods=5, tz="UTC"), "Close": [90, 91, 92, 93, 94], "Volume": [100]*5})
    mock_ticker = MagicMock()
    mock_ticker.info = {"shortName": "Crown Castle Inc.", "currentPrice": 94.0, "marketCap": 38_000_000_000}
    mock_ticker.history.return_value = hist_df

    with patch("yfinance.Ticker", return_value=mock_ticker), patch(
        "src.data_fetch.fetch_sec_filings", return_value=("0001051470", [{"form": "10-Q", "date": "2026-11-04", "url": "https://sec.gov/x"}])
    ):
        bundle = fetch_ticker_bundle("CCI", "TestAgent/1.0", tmp_path)

    assert bundle["ticker"] == "CCI"
    assert bundle["price"] == 94.0
    assert (tmp_path / "fundamentals" / "CCI.json").exists()
    assert len(bundle["filings"]) == 1

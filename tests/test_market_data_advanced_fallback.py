"""Coinbase Exchange outage fallback (2026-12-19 maintenance 503s).

Exchange candles 503'd during maintenance, the only fallback was
yfinance (which raises when Yahoo throttles Actions runners), and every
book step crashed. The Advanced Trade public candles endpoint serves
the same BTC-USD candles unauthenticated; _coinbase_chunk must fall
back to it and return identical wire rows
[ts_unix, low, high, open, close, volume] so every consumer
(market_data cache/full fetch, Book #6 data layer) is unchanged.
"""

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import data.market_data as md

START = datetime(2026, 12, 19, 15, tzinfo=timezone.utc)
END = START + timedelta(hours=3)


class _Resp:
    def __init__(self, status, payload=None, text=""):
        self.status_code = status
        self._payload = payload
        self.text = text

    def json(self):
        return self._payload


def test_exchange_503_falls_back_to_advanced_trade(monkeypatch):
    calls = []

    def fake_get(url, params=None, headers=None, timeout=None):
        calls.append(url)
        if "api.exchange.coinbase.com" in url:
            return _Resp(503, text="maintenance")
        assert "api.coinbase.com/api/v3/brokerage/market/products" in url
        assert params["granularity"] == "ONE_HOUR"
        return _Resp(200, {"candles": [
            {"start": str(int(START.timestamp())), "low": "99.0",
             "high": "101.0", "open": "100.0", "close": "100.5",
             "volume": "10.0"},
            {"start": str(int(START.timestamp()) + 3600), "low": "100.0",
             "high": "102.0", "open": "100.5", "close": "101.5",
             "volume": "11.0"},
        ]})

    monkeypatch.setattr(md.requests, "get", fake_get)
    monkeypatch.setattr(md.time, "sleep", lambda s: None)
    rows = md._coinbase_chunk("BTC-USD", START, END)
    assert rows == [
        [int(START.timestamp()), 99.0, 101.0, 100.0, 100.5, 10.0],
        [int(START.timestamp()) + 3600, 100.0, 102.0, 100.5, 101.5, 11.0],
    ]
    assert any("api.exchange" in u for u in calls)
    assert any("brokerage/market" in u for u in calls)


def test_both_sources_down_still_raises(monkeypatch):
    def fake_get(url, params=None, headers=None, timeout=None):
        return _Resp(503, text="maintenance")

    monkeypatch.setattr(md.requests, "get", fake_get)
    monkeypatch.setattr(md.time, "sleep", lambda s: None)
    try:
        md._coinbase_chunk("BTC-USD", START, END)
    except RuntimeError as e:
        assert "503" in str(e)
    else:
        raise AssertionError("chunk must raise when both sources are down")

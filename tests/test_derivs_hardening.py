"""Hardening tests from Claude's 2026-12-19 critique of the OI collector
repair: watchdog must verify against the DB (not only the collector's
self-report), proxy-env absence must fail loud, truncated bodies and
empty venue data must be errors, never silent freshness.
"""
import importlib.util
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import derivs_collector as dc

_spec = importlib.util.spec_from_file_location(
    "derivs_watchdog",
    Path(__file__).resolve().parents[1] / "system" / "derivs_watchdog.py")
wd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(wd)

NOW = 1797717600  # hour-aligned


def fresh_status():
    series = {name: {"max_ts": NOW - 3600} for name in wd.HOURLY_SERIES}
    series["okx/funding_rate_8h"] = {"max_ts": NOW - 3600}
    return {"updated_ts": NOW - 600, "ok": True, "series": series,
            "last_detail": {"errors": []}}


def fresh_db():
    db = {name: {"max_ts": NOW - 3600, "missing_72h": 0}
          for name in wd.HOURLY_SERIES}
    db["okx/funding_rate_8h"] = {"max_ts": NOW - 3600, "missing_72h": 0}
    return db


# ---------- watchdog: DB truth over self-report ----------

def test_assess_ok_when_status_and_db_fresh():
    state, _ = wd.assess(fresh_status(), now=NOW, db=fresh_db())
    assert state == "ok"


def test_assess_degraded_when_db_behind_fresh_status():
    # The 2026-12-19 failure shape: status claims fresh, DB is stale.
    db = fresh_db()
    db["okx/oi_ccy_hourly"] = {"max_ts": NOW - 6 * 3600, "missing_72h": 0}
    state, why = wd.assess(fresh_status(), now=NOW, db=db)
    assert state == "degraded"
    assert "oi_ccy_hourly" in why


def test_assess_degraded_on_middle_gap():
    db = fresh_db()
    db["okx/mark_candle_1h"] = {"max_ts": NOW - 3600, "missing_72h": 3}
    state, why = wd.assess(fresh_status(), now=NOW, db=db)
    assert state == "degraded"
    assert "mark_candle_1h" in why


def test_assess_degraded_when_db_unreadable():
    state, why = wd.assess(fresh_status(), now=NOW,
                           db={"error": "unable to open"})
    assert state == "degraded"
    assert "db" in why.lower()


def test_assess_without_db_keeps_status_only_behavior():
    state, _ = wd.assess(fresh_status(), now=NOW)
    assert state == "ok"


# ---------- collector: proxy env assert ----------

def test_proxy_env_missing_fails_loud():
    with pytest.raises(RuntimeError, match="proxy_env_missing"):
        dc.assert_proxy_env({})


def test_proxy_env_present_ok():
    dc.assert_proxy_env({"https_proxy": "http://proxy:1"})


def test_proxy_env_direct_override():
    dc.assert_proxy_env({"DERIVS_ALLOW_DIRECT": "1"})


# ---------- collector: empty venue data is an error ----------

def test_okx_empty_data_raises(monkeypatch):
    monkeypatch.setattr(dc, "get_json",
                        lambda url: {"code": "0", "data": []})
    with pytest.raises(RuntimeError, match="empty"):
        dc.okx("/api/v5/public/funding-rate-history?instId=BTC-USDT-SWAP")


def test_okx_empty_allowed_where_legit(monkeypatch):
    monkeypatch.setattr(dc, "get_json",
                        lambda url: {"code": "0", "data": []})
    assert dc.okx("/x", allow_empty=True) == []


def test_deribit_error_object_raises(monkeypatch):
    monkeypatch.setattr(dc, "get_json",
                        lambda url: {"error": {"code": 1, "message": "x"}})
    with pytest.raises(RuntimeError):
        dc.deribit("/api/v2/public/ticker?instrument_name=BTC-PERPETUAL")


def test_deribit_empty_result_raises(monkeypatch):
    monkeypatch.setattr(dc, "get_json", lambda url: {"result": []})
    with pytest.raises(RuntimeError, match="empty"):
        dc.deribit("/api/v2/public/get_funding_rate_history")


# ---------- collector: truncated body detected ----------

class _Resp:
    def __init__(self, body, headers):
        self._body, self.headers = body, headers

    def read(self, n=-1):
        out, self._body = self._body, b""
        return out

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_get_json_content_length_mismatch_retries_then_raises(monkeypatch):
    calls = []

    def fake_urlopen(req, timeout=None):
        calls.append(1)
        return _Resp(b'{"code":"0"}', {"Content-Length": "999"})

    monkeypatch.setattr(dc.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(dc.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="GET failed"):
        dc.get_json("https://example.invalid/x", retries=3)
    assert len(calls) == 3


def test_get_json_content_length_match_ok(monkeypatch):
    body = b'{"code": "0", "data": [1]}'
    monkeypatch.setattr(
        dc.urllib.request, "urlopen",
        lambda req, timeout=None: _Resp(
            body, {"Content-Length": str(len(body))}))
    assert dc.get_json("https://example.invalid/x")["data"] == [1]


# ---------- watchdog: recovery outcome label (2026-12-27) ----------
# A wiped timer recovered + triggered run advanced, but one step errored
# transiently with every series fresh. That printed FAILED and pinged
# Kass, then the identical state printed DEGRADED on the next wake.
# Recovery that lands in degraded is DEGRADED (silent inside its bound),
# never FAILED; FAILED is only for a recovery that did not land.

def test_recovery_landing_degraded_is_degraded_not_failed():
    assert wd.recovery_outcome("degraded", advanced=True,
                               timer_is_active=True) == "DEGRADED"


def test_recovery_landing_ok_is_recovered():
    assert wd.recovery_outcome("ok", advanced=True,
                               timer_is_active=True) == "RECOVERED"


def test_recovery_not_advanced_keeps_waiting():
    assert wd.recovery_outcome("degraded", advanced=False,
                               timer_is_active=True) is None
    assert wd.recovery_outcome("ok", advanced=False,
                               timer_is_active=True) is None


def test_recovery_landing_failed_stays_failed():
    assert wd.recovery_outcome("failed", advanced=True,
                               timer_is_active=True) == "FAILED"


def test_recovery_timer_still_down_stays_failed():
    assert wd.recovery_outcome("degraded", advanced=True,
                               timer_is_active=False) == "FAILED"

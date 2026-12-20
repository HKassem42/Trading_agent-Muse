"""Adversarial tests for the OI/funding forward collector parsers + storage.

Fixtures mirror live OKX/Deribit public payload shapes probed 2026-12-19.
Rules under test: hour alignment (UTC epoch), missing fields are skipped
(never zero-filled), unconfirmed candles are not stored, duplicates and
out-of-order rows upsert idempotently, gaps are recorded and resolved.
"""
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import derivs_collector as dc


# ---------- parsing / alignment ----------

def test_funding_parse_ok():
    rows = [{"fundingTime": "1797696000000", "fundingRate": "0.0000406",
             "realizedRate": "0.0000406"}]
    pts, skipped = dc.parse_funding(rows)
    assert skipped == 0
    assert pts == [(1797696000, 0.0000406, 0.0000406, None, None)]


def test_funding_missing_rate_skipped_not_zero():
    rows = [{"fundingTime": "1797696000000"},
            {"fundingTime": "1797667200000", "fundingRate": ""},
            {"fundingRate": "0.0001"}]
    pts, skipped = dc.parse_funding(rows)
    assert pts == [] and skipped == 3


def test_funding_non_8h_aligned_skipped():
    rows = [{"fundingTime": "1797699600000", "fundingRate": "0.0001"}]  # +1h
    pts, skipped = dc.parse_funding(rows)
    assert pts == [] and skipped == 1


def test_oi_hist_parse_and_alignment():
    rows = [["1797696000000", "3269238.03", "32693.901", "1543417081.68"],
            ["1797697800000", "1", "2", "3"]]  # +30min: misaligned
    pts, skipped = dc.parse_oi_hist(rows)
    assert skipped == 1
    # v1=oi_btc, v2=oi_usd, v3=contracts
    assert pts == [(1797696000, 32693.901, 1543417081.68, 3269238.03, None)]


def test_ls_ratio_parse_missing_skipped():
    rows = [["1797696000000", "1.87"], ["1797692400000", None],
            ["1797688800000", "abc"]]
    pts, skipped = dc.parse_ls_ratio(rows)
    assert pts == [(1797696000, 1.87, None, None, None)] and skipped == 2


def test_candles_unconfirmed_not_stored():
    rows = [["1797696000000", "47225.9", "47248", "47139.9", "47195", "0"],
            ["1797692400000", "1", "2", "0.5", "1.5", "1"]]
    pts, skipped = dc.parse_candles(rows)
    assert pts == [(1797692400, 1.0, 2.0, 0.5, 1.5)] and skipped == 1


def test_candles_eth_btc_extra_fields_ignored():
    rows = [["1797692400000", "0.033", "0.0331", "0.0329", "0.03305",
             "10", "0.33", "0.33", "1"]]
    pts, skipped = dc.parse_candles(rows)
    assert skipped == 0 and pts[0][4] == 0.03305


def test_deribit_funding_parse():
    rows = [{"timestamp": 1766001600000, "interest_8h": 1.3e-5,
             "interest_1h": 5.7e-8, "index_price": 85988.37},
            {"timestamp": 1766003400000, "interest_8h": 1e-5}]  # +30min
    pts, skipped = dc.parse_deribit_funding(rows)
    assert skipped == 1
    assert pts == [(1766001600, 1.3e-5, 5.7e-8, 85988.37, None)]


def test_liquidation_parse_dedupe_key_fields():
    payload = [{"details": [
        {"bkLoss": "0", "bkPx": "47141.1", "posSide": "long",
         "side": "sell", "sz": "1.55", "time": 1797696590337},
        {"bkPx": "47100", "posSide": "short", "side": "buy",
         "sz": "2", "time": 1797696591000},
        {"posSide": "long", "side": "sell", "sz": "1"}]}]  # no time/px
    evts, skipped = dc.parse_liquidations(payload)
    assert skipped == 1 and len(evts) == 2
    assert evts[0][0] == 1797696590337 and evts[0][4] == 1.55


# ---------- storage idempotency / gaps ----------

def _db(tmp_path):
    conn = sqlite3.connect(tmp_path / "t.db")
    dc.init_db(conn)
    return conn


def test_upsert_idempotent_and_out_of_order(tmp_path):
    conn = _db(tmp_path)
    pts = [(7200, 2.0, None, None, None), (3600, 1.0, None, None, None),
           (7200, 2.0, None, None, None)]
    dc.upsert_points(conn, "okx", "long_short_ratio", pts, collected_at=100)
    dc.upsert_points(conn, "okx", "long_short_ratio", pts, collected_at=200)
    rows = conn.execute(
        "SELECT ts, v1 FROM points ORDER BY ts").fetchall()
    assert rows == [(3600, 1.0), (7200, 2.0)]


def test_upsert_updates_revised_value(tmp_path):
    conn = _db(tmp_path)
    dc.upsert_points(conn, "okx", "mark_candle_1h",
                     [(3600, 1, 2, 0.5, 1.5)], collected_at=100)
    dc.upsert_points(conn, "okx", "mark_candle_1h",
                     [(3600, 1, 2, 0.5, 1.6)], collected_at=200)
    rows = conn.execute("SELECT v4, collected_at FROM points").fetchall()
    assert rows == [(1.6, 200)]


def test_gap_recorded_then_resolved(tmp_path):
    conn = _db(tmp_path)
    dc.upsert_points(conn, "okx", "oi_swap_hourly",
                     [(3600, 1, None, None, None),
                      (10800, 3, None, None, None)], collected_at=100)
    dc.refresh_gaps(conn, "okx", "oi_swap_hourly", now=200)
    gaps = conn.execute(
        "SELECT ts, resolved_at FROM gaps ORDER BY ts").fetchall()
    assert gaps == [(7200, None)]
    dc.upsert_points(conn, "okx", "oi_swap_hourly",
                     [(7200, 2, None, None, None)], collected_at=300)
    dc.refresh_gaps(conn, "okx", "oi_swap_hourly", now=400)
    gaps = conn.execute("SELECT ts, resolved_at FROM gaps").fetchall()
    assert gaps == [(7200, 400)]


def test_gap_refresh_no_series_no_crash(tmp_path):
    conn = _db(tmp_path)
    dc.refresh_gaps(conn, "okx", "oi_swap_hourly", now=200)  # empty series
    assert conn.execute("SELECT COUNT(*) FROM gaps").fetchone()[0] == 0


def test_hour_floor_utc():
    assert dc.hour_floor(1797696590) == 1797696000
    assert dc.hour_floor(1797696000) == 1797696000


# ---------- HTTP read path / watchdog honesty (2026-12-19 outage) ----------

def test_get_json_decodes_gzip(monkeypatch):
    import gzip as gz
    import io
    import json as js

    class Resp(io.BytesIO):
        headers = {"Content-Encoding": "gzip"}
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    payload = gz.compress(js.dumps({"code": "0", "data": [1]}).encode())
    monkeypatch.setattr(dc.urllib.request, "urlopen",
                        lambda req, timeout=None: Resp(payload))
    assert dc.get_json("https://example.invalid/x") == {"code": "0", "data": [1]}


def _watchdog():
    import importlib.util
    p = Path(__file__).resolve().parents[1] / "system" / "derivs_watchdog.py"
    spec = importlib.util.spec_from_file_location("derivs_watchdog", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _status(now, max_ts, errors=()):
    series = {f"{v}/{s}": {"rows": 1, "min_ts": max_ts, "max_ts": max_ts}
              for v, s in dc.HOURLY_SERIES}
    series["okx/funding_rate_8h"] = {"rows": 1, "min_ts": max_ts,
                                     "max_ts": max_ts - (max_ts % (8 * 3600))}
    series["okx/snapshot"] = {"rows": 1, "min_ts": max_ts, "max_ts": max_ts}
    series["deribit/snapshot"] = {"rows": 1, "min_ts": max_ts, "max_ts": max_ts}
    return {"updated_ts": now, "ok": True, "series": series,
            "last_detail": {"errors": list(errors)}}


def test_watchdog_stale_series_not_ok_despite_ok_true():
    wd = _watchdog()
    now = 1797710400  # 2026-12-19T20:00Z
    st = _status(now, now - 4 * 3600, errors=["okx_oi_hist"])
    state, why = wd.assess(st, now)
    assert state != "ok"
    assert "oi_swap_hourly" in why


def test_watchdog_fresh_series_ok():
    wd = _watchdog()
    now = 1797710400 + 600
    st = _status(now, 1797710400 - 3600)
    state, why = wd.assess(st, now)
    assert state == "ok", why


def test_watchdog_step_errors_not_ok():
    wd = _watchdog()
    now = 1797710400 + 600
    st = _status(now, 1797710400 - 3600, errors=["okx_mark"])
    state, why = wd.assess(st, now)
    assert state == "degraded" and "okx_mark" in why

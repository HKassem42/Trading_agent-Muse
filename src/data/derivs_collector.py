"""OI / funding / basis forward collector (launched 2026-12-19, Kass-approved).

Why: Binance/Bybit OI, basis and long/short history endpoints cap at
~30 days (scout 2026-12-19), so a forward dataset only exists if we start
collecting now. Binance (HTTP 451) and Bybit (HTTP 403) are geo-blocked
from this VM (verified live 2026-12-19), so the primary venue is OKX
public REST (no keys) with Deribit as a second venue for funding/OI.
Stdlib only -- no ccxt dependency needed for these endpoints.

Storage: data/derivs.db (SQLite, same pattern as data/l2_book.db).
Table `points` is long-format: (venue, series, ts, v1..v4, collected_at),
ts = UTC epoch seconds, hour-aligned for hourly series. Series meanings:

  okx/funding_rate_8h   ts=funding time (8h grid)  v1=rate v2=realizedRate
  okx/oi_swap_hourly    BTC-USDT-SWAP rubik OI     v1=oi_btc v2=oi_usd v3=contracts
                        (endpoint serves only ~100 hourly rows -- forward
                        collection is the only way this series grows)
  okx/oi_ccy_hourly     all BTC contracts (rubik)  v1=oi_usd v2=volume_usd (30d cap)
  okx/long_short_ratio  account ratio, ccy=BTC     v1=ratio (30d cap)
  okx/mark_candle_1h    BTC-USDT-SWAP mark OHLC    v1..v4 = o,h,l,c
  okx/index_candle_1h   BTC-USDT index OHLC        v1..v4 = o,h,l,c
                        (basis = mark_c / index_c - 1 per hour)
  okx/eth_btc_1h        ETH-BTC spot OHLC          v1..v4 = o,h,l,c
  okx/snapshot          at collection hour         v1=oi_btc v2=next funding
                                                   v3=mark_px v4=index_px
  deribit/funding_1h    BTC-PERPETUAL             v1=interest_8h v2=interest_1h
                                                   v3=index_price
  deribit/snapshot      at collection hour         v1=oi_usd v2=current_funding
                                                   v3=mark_px v4=index_px

Table `liq_events`: OKX filled liquidation orders (public), one row per
detail, deduped on (venue, ts_ms, side, pos_side, sz, bk_px). The endpoint
serves only the most recent ~100 details, so hourly collection can miss
events in a liquidation cascade -- runs log the oldest event seen so a
truncation gap is visible, never silently assumed complete.

Table `gaps`: expected-but-missing hours for hourly series (detected_at /
resolved_at). Missing data stays missing: nothing is interpolated or
zero-filled, ever. Unconfirmed (in-progress) candles are not stored.

Table `runs`: one row per collector invocation with per-series counts.

Modes:
  python -m src.data.derivs_collector            forward pull (hourly timer)
  python -m src.data.derivs_collector --backfill deep history pull (one-off,
                                                  resumable via upserts)
Liveness: data/derivs_status.json rewritten every run.
Supervision: system/tam-derivs-collector.{service,timer} +
system/derivs_watchdog.py (see src/data/README_derivs.md).
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import os
import random
import sqlite3
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT / "data" / "derivs.db"
STATUS_PATH = PROJECT / "data" / "derivs_status.json"
OKX = "https://www.okx.com"
DERIBIT = "https://www.deribit.com"
UA = {"User-Agent": "tam-derivs-collector/1.0 (paper-trading research)",
      "Accept": "application/json", "Accept-Encoding": "gzip"}
HOUR = 3600
HOURLY_SERIES = [("okx", "oi_swap_hourly"), ("okx", "oi_ccy_hourly"),
                 ("okx", "long_short_ratio"), ("okx", "mark_candle_1h"),
                 ("okx", "index_candle_1h"), ("okx", "eth_btc_1h"),
                 ("deribit", "funding_1h")]
BACKFILL_START = 1546300800  # 2019-01-01T00:00:00Z (candles/funding floor)

log = logging.getLogger("derivs_collector")


# ---------------- pure parsing (unit-tested) ----------------

def hour_floor(ts: int) -> int:
    return ts - (ts % HOUR)


def _f(x):
    """Float or None; empty/missing/garbage -> None (never 0)."""
    if x is None or x == "":
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _ts_s(ms) -> int | None:
    v = _f(ms)
    return None if v is None else int(v) // 1000


def parse_funding(rows):
    """OKX funding-rate-history rows -> points. 8h grid enforced."""
    pts, skipped = [], 0
    for r in rows or []:
        ts, rate = _ts_s(r.get("fundingTime")), _f(r.get("fundingRate"))
        if ts is None or rate is None or ts % (8 * HOUR) != 0:
            skipped += 1
            continue
        pts.append((ts, rate, _f(r.get("realizedRate")), None, None))
    return pts, skipped


def parse_oi_hist(rows):
    """OKX rubik open-interest-history: [ts, contracts, oi_ccy, oi_usd]."""
    pts, skipped = [], 0
    for r in rows or []:
        if not isinstance(r, (list, tuple)) or len(r) < 4:
            skipped += 1
            continue
        ts, contracts, oi_btc, oi_usd = _ts_s(r[0]), _f(r[1]), _f(r[2]), _f(r[3])
        if ts is None or oi_btc is None or ts % HOUR != 0:
            skipped += 1
            continue
        pts.append((ts, oi_btc, oi_usd, contracts, None))
    return pts, skipped


def parse_oi_volume(rows):
    """OKX rubik open-interest-volume: [ts, oi_usd, volume_usd]."""
    pts, skipped = [], 0
    for r in rows or []:
        if not isinstance(r, (list, tuple)) or len(r) < 3:
            skipped += 1
            continue
        ts, oi_usd, vol = _ts_s(r[0]), _f(r[1]), _f(r[2])
        if ts is None or oi_usd is None or ts % HOUR != 0:
            skipped += 1
            continue
        pts.append((ts, oi_usd, vol, None, None))
    return pts, skipped


def parse_ls_ratio(rows):
    """OKX rubik long-short-account-ratio: [ts, ratio]."""
    pts, skipped = [], 0
    for r in rows or []:
        if not isinstance(r, (list, tuple)) or len(r) < 2:
            skipped += 1
            continue
        ts, ratio = _ts_s(r[0]), _f(r[1])
        if ts is None or ratio is None or ts % HOUR != 0:
            skipped += 1
            continue
        pts.append((ts, ratio, None, None, None))
    return pts, skipped


def parse_candles(rows):
    """OKX candles [ts,o,h,l,c,...,confirm]; confirm flag is last field.
    Only confirmed (closed) candles are stored."""
    pts, skipped = [], 0
    for r in rows or []:
        if not isinstance(r, (list, tuple)) or len(r) < 6:
            skipped += 1
            continue
        ts = _ts_s(r[0])
        ohlc = [_f(r[i]) for i in range(1, 5)]
        if ts is None or ts % HOUR != 0 or any(v is None for v in ohlc) \
                or str(r[-1]) != "1":
            skipped += 1
            continue
        pts.append((ts, *ohlc))
    return pts, skipped


def parse_deribit_funding(rows):
    pts, skipped = [], 0
    for r in rows or []:
        ts = _ts_s(r.get("timestamp"))
        i8 = _f(r.get("interest_8h"))
        if ts is None or i8 is None or ts % HOUR != 0:
            skipped += 1
            continue
        pts.append((ts, i8, _f(r.get("interest_1h")),
                    _f(r.get("index_price")), None))
    return pts, skipped


def parse_liquidations(payload):
    """OKX liquidation-orders -> (ts_ms, side, pos_side, bk_px, sz, bk_loss)."""
    evts, skipped = [], 0
    for group in payload or []:
        for d in group.get("details", []) or []:
            ts_ms, px, sz = d.get("time"), _f(d.get("bkPx")), _f(d.get("sz"))
            if ts_ms is None or px is None or sz is None \
                    or not d.get("side") or not d.get("posSide"):
                skipped += 1
                continue
            evts.append((int(ts_ms), d["side"], d["posSide"], px, sz,
                         _f(d.get("bkLoss"))))
    return evts, skipped


# ---------------- storage ----------------

SCHEMA = """
CREATE TABLE IF NOT EXISTS points(
  venue TEXT NOT NULL, series TEXT NOT NULL, ts INTEGER NOT NULL,
  v1 REAL, v2 REAL, v3 REAL, v4 REAL, collected_at INTEGER NOT NULL,
  PRIMARY KEY(venue, series, ts));
CREATE TABLE IF NOT EXISTS liq_events(
  venue TEXT NOT NULL, ts_ms INTEGER NOT NULL, side TEXT NOT NULL,
  pos_side TEXT NOT NULL, bk_px REAL NOT NULL, sz_contracts REAL NOT NULL,
  bk_loss REAL, collected_at INTEGER NOT NULL,
  PRIMARY KEY(venue, ts_ms, side, pos_side, sz_contracts, bk_px));
CREATE TABLE IF NOT EXISTS gaps(
  venue TEXT NOT NULL, series TEXT NOT NULL, ts INTEGER NOT NULL,
  detected_at INTEGER NOT NULL, resolved_at INTEGER,
  PRIMARY KEY(venue, series, ts));
CREATE TABLE IF NOT EXISTS runs(
  id INTEGER PRIMARY KEY AUTOINCREMENT, started_at INTEGER NOT NULL,
  finished_at INTEGER, ok INTEGER, detail TEXT);
"""


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    conn.commit()


def upsert_points(conn, venue, series, pts, collected_at):
    conn.executemany(
        "INSERT INTO points VALUES (?,?,?,?,?,?,?,?) "
        "ON CONFLICT(venue,series,ts) DO UPDATE SET "
        "v1=excluded.v1, v2=excluded.v2, v3=excluded.v3, v4=excluded.v4, "
        "collected_at=excluded.collected_at",
        [(venue, series, ts, v1, v2, v3, v4, collected_at)
         for ts, v1, v2, v3, v4 in pts])
    conn.commit()
    return len(pts)


def upsert_liquidations(conn, evts, collected_at):
    before = conn.total_changes
    conn.executemany(
        "INSERT OR IGNORE INTO liq_events VALUES ('okx',?,?,?,?,?,?,?)",
        [(ts, side, pos, px, sz, loss, collected_at)
         for ts, side, pos, px, sz, loss in evts])
    conn.commit()
    return conn.total_changes - before


def refresh_gaps(conn, venue, series, now, lookback_hours=24 * 45):
    """Record missing expected hours (bounded lookback so deep backfill
    holes don't flood); mark resolved when a point appears."""
    row = conn.execute(
        "SELECT MIN(ts), MAX(ts) FROM points WHERE venue=? AND series=?",
        (venue, series)).fetchone()
    if not row or row[0] is None:
        return 0
    lo = max(row[0], row[1] - lookback_hours * HOUR)
    have = {r[0] for r in conn.execute(
        "SELECT ts FROM points WHERE venue=? AND series=? AND ts>=?",
        (venue, series, lo))}
    missing = [t for t in range(lo, row[1] + 1, HOUR) if t not in have]
    conn.executemany(
        "INSERT OR IGNORE INTO gaps VALUES (?,?,?,?,NULL)",
        [(venue, series, t, now) for t in missing])
    conn.execute(
        "UPDATE gaps SET resolved_at=? WHERE venue=? AND series=? "
        "AND resolved_at IS NULL AND ts IN "
        "(SELECT ts FROM points WHERE venue=? AND series=?)",
        (now, venue, series, venue, series))
    conn.commit()
    return len(missing)


# ---------------- HTTP (public, no keys) ----------------

PROXY_VARS = ("https_proxy", "HTTPS_PROXY", "http_proxy", "HTTP_PROXY",
              "all_proxy", "ALL_PROXY")


def assert_proxy_env(env=None):
    """Fail loud if the egress-proxy environment is absent.

    2026-12-19: the systemd unit lacked EnvironmentFile, ran direct,
    and large history responses truncated silently for ~5h. The unit
    keeps the optional `-` prefix (so it still loads after a VM
    replacement before /etc/environment is recreated); this assert is
    the loud failure instead -- status ok=false, watchdog FAILED.
    DERIVS_ALLOW_DIRECT=1 is the explicit escape hatch if egress ever
    legitimately goes direct.
    """
    env = os.environ if env is None else env
    if env.get("DERIVS_ALLOW_DIRECT"):
        return
    if any(env.get(v) for v in PROXY_VARS):
        return
    raise RuntimeError(
        "proxy_env_missing: no proxy variable in environment; "
        "refusing to run direct (see 2026-12-19 truncation outage). "
        "Set DERIVS_ALLOW_DIRECT=1 only if direct egress is intended.")


def get_json(url, retries=6):
    """GET JSON with gzip + chunked reads + backoff retries.

    2026-12-19 outage: under systemd the service lacked the egress-proxy
    environment the shell has (/etc/environment), and the direct path
    truncated every large chunked history response (IncompleteRead)
    while small snapshot responses succeeded. The unit now loads
    EnvironmentFile=-/etc/environment; gzip keeps payloads small and
    retries ride out transient resets. Proxy credentials never live
    in this repo -- they come from the runtime environment only.
    """
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=25) as r:
                chunks = []
                while True:
                    chunk = r.read(65536)
                    if not chunk:
                        break
                    chunks.append(chunk)
                body = b"".join(chunks)
                cl = r.headers.get("Content-Length")
                if cl is not None and len(body) != int(cl):
                    raise IOError(
                        f"truncated body: {len(body)} of {cl} bytes")
                if (r.headers.get("Content-Encoding") or "").lower() == "gzip":
                    body = gzip.decompress(body)
                return json.loads(body.decode())
        except Exception as e:  # noqa: BLE001 - retry then surface
            last = e
            if attempt + 1 < retries:
                time.sleep(min(2 ** (attempt + 1), 15)
                           + random.uniform(0, 1))
    raise RuntimeError(f"GET failed {url}: {last}")


def okx(path, allow_empty=False):
    """OKX returns HTTP 200 with errors in `code`; empty data on a
    history/snapshot endpoint is a step error, never silent freshness.
    allow_empty only where empty is legitimate (liquidations, and
    backfill pagination reaching inception)."""
    d = get_json(OKX + path)
    if str(d.get("code")) != "0":
        raise RuntimeError(f"OKX {path}: code={d.get('code')} {d.get('msg')}")
    data = d.get("data") or []
    if not data and not allow_empty:
        raise RuntimeError(f"OKX {path}: empty data")
    return data


def deribit(path, allow_empty=False):
    d = get_json(DERIBIT + path)
    if "result" not in d:
        raise RuntimeError(f"Deribit {path}: {str(d)[:200]}")
    if not d["result"] and not allow_empty:
        raise RuntimeError(f"Deribit {path}: empty result")
    return d["result"]


# ---------------- collection steps ----------------

def collect_forward(conn, now):
    """One hourly pull. Every step re-pulls a recent window, so a missed
    hour self-heals within each endpoint's cap. Steps fail independently."""
    detail = {}

    def step(name, fn):
        try:
            detail[name] = fn()
        except Exception as e:  # noqa: BLE001 - recorded, not fatal
            detail[name] = {"error": str(e)[:300]}
            log.warning("step %s failed: %s", name, e)
        time.sleep(0.4)  # pace bursts; truncation is burst-correlated

    def funding():
        pts, sk = parse_funding(okx(
            "/api/v5/public/funding-rate-history"
            "?instId=BTC-USDT-SWAP&limit=30"))
        return {"n": upsert_points(conn, "okx", "funding_rate_8h", pts, now),
                "skipped": sk}

    def oi_hist():
        pts, sk = parse_oi_hist(okx(
            "/api/v5/rubik/stat/contracts/open-interest-history"
            "?instId=BTC-USDT-SWAP&period=1H"))
        return {"n": upsert_points(conn, "okx", "oi_swap_hourly", pts, now),
                "skipped": sk}

    def oi_ccy():
        pts, sk = parse_oi_volume(okx(
            "/api/v5/rubik/stat/contracts/open-interest-volume"
            f"?ccy=BTC&period=1H&begin={(now - 7 * 86400) * 1000}"))
        return {"n": upsert_points(conn, "okx", "oi_ccy_hourly", pts, now),
                "skipped": sk}

    def ls():
        pts, sk = parse_ls_ratio(okx(
            "/api/v5/rubik/stat/contracts/long-short-account-ratio"
            f"?ccy=BTC&period=1H&begin={(now - 7 * 86400) * 1000}"))
        return {"n": upsert_points(conn, "okx", "long_short_ratio", pts, now),
                "skipped": sk}

    def candles(series, path):
        def fn():
            pts, sk = parse_candles(okx(path))
            return {"n": upsert_points(conn, "okx", series, pts, now),
                    "skipped": sk}
        return fn

    def liquidations():
        evts, sk = parse_liquidations(okx(
            "/api/v5/public/liquidation-orders?instType=SWAP"
            "&instFamily=BTC-USDT&state=filled&limit=100",
            allow_empty=True))
        new = upsert_liquidations(conn, evts, now)
        oldest = min((e[0] for e in evts), default=None)
        return {"seen": len(evts), "new": new, "skipped": sk,
                "oldest_seen_ms": oldest}

    def okx_snapshot():
        oi = okx("/api/v5/public/open-interest"
                 "?instType=SWAP&instId=BTC-USDT-SWAP")[0]
        fr = okx("/api/v5/public/funding-rate?instId=BTC-USDT-SWAP")[0]
        mark = okx("/api/v5/public/mark-price"
                   "?instType=SWAP&instId=BTC-USDT-SWAP")[0]
        idx = okx("/api/v5/market/index-tickers?quoteCcy=USD&instId=BTC-USD")[0]
        pt = (hour_floor(now), _f(oi.get("oiCcy")),
              _f(fr.get("fundingRate")), _f(mark.get("markPx")),
              _f(idx.get("idxPx")))
        if pt[1] is None and pt[3] is None:
            raise RuntimeError("snapshot empty")
        return {"n": upsert_points(conn, "okx", "snapshot", [pt], now),
                "oi_btc": pt[1], "next_funding": pt[2]}

    def deribit_funding():
        start = (now - 7 * 86400) * 1000
        rows = deribit("/api/v2/public/get_funding_rate_history"
                       "?instrument_name=BTC-PERPETUAL"
                       f"&start_timestamp={start}&end_timestamp={now * 1000}")
        pts, sk = parse_deribit_funding(rows)
        return {"n": upsert_points(conn, "deribit", "funding_1h", pts, now),
                "skipped": sk}

    def deribit_snapshot():
        t = deribit("/api/v2/public/ticker?instrument_name=BTC-PERPETUAL")
        pt = (hour_floor(now), _f(t.get("open_interest")),
              _f(t.get("current_funding")), _f(t.get("mark_price")),
              _f(t.get("index_price")))
        return {"n": upsert_points(conn, "deribit", "snapshot", [pt], now),
                "oi_usd": pt[1]}

    step("okx_funding", funding)
    step("okx_oi_hist", oi_hist)
    step("okx_oi_ccy", oi_ccy)
    step("okx_ls", ls)
    step("okx_mark", candles("mark_candle_1h",
         "/api/v5/market/history-mark-price-candles"
         "?instId=BTC-USDT-SWAP&bar=1H&limit=100"))
    step("okx_index", candles("index_candle_1h",
         "/api/v5/market/history-index-candles?instId=BTC-USDT&bar=1H&limit=100"))
    step("okx_eth_btc", candles("eth_btc_1h",
         "/api/v5/market/history-candles?instId=ETH-BTC&bar=1H&limit=100"))
    step("okx_liquidations", liquidations)
    step("okx_snapshot", okx_snapshot)
    step("deribit_funding", deribit_funding)
    step("deribit_snapshot", deribit_snapshot)

    gaps = {f"{v}/{s}": refresh_gaps(conn, v, s, now)
            for v, s in HOURLY_SERIES}
    detail["open_gaps_45d"] = gaps
    return detail


def _paginate_okx_candles(conn, series, path, now, start_ts):
    """Walk history candles backwards with the `after` cursor (records
    earlier than cursor). Stops at start_ts or when a page is empty."""
    total, cursor = 0, None
    while True:
        url = path + (f"&after={cursor}" if cursor else "")
        rows = okx(url, allow_empty=True)
        if not rows:
            break
        pts, _ = parse_candles(rows)
        total += upsert_points(conn, "okx", series, pts, now)
        oldest_ms = int(rows[-1][0])
        if oldest_ms // 1000 <= start_ts or len(rows) < 300:
            break
        cursor = oldest_ms
        time.sleep(0.15)  # polite: well under OKX public rate limits
    return total


def collect_backfill(conn, now, start_ts=BACKFILL_START):
    detail = {}
    # OKX funding: page backwards by exact fundingTime cursor to inception
    total, cursor = 0, None
    while True:
        url = ("/api/v5/public/funding-rate-history"
               "?instId=BTC-USDT-SWAP&limit=100")
        if cursor:
            url += f"&after={cursor}"
        rows = okx(url, allow_empty=True)
        if not rows:
            break
        pts, _ = parse_funding(rows)
        total += upsert_points(conn, "okx", "funding_rate_8h", pts, now)
        cursor = rows[-1]["fundingTime"]
        if int(cursor) // 1000 <= start_ts or len(rows) < 100:
            break
        time.sleep(0.15)
    detail["okx_funding_backfill"] = total

    for series, path in [
            ("mark_candle_1h", "/api/v5/market/history-mark-price-candles"
             "?instId=BTC-USDT-SWAP&bar=1H&limit=300"),
            ("index_candle_1h", "/api/v5/market/history-index-candles"
             "?instId=BTC-USDT&bar=1H&limit=300"),
            ("eth_btc_1h", "/api/v5/market/history-candles"
             "?instId=ETH-BTC&bar=1H&limit=300")]:
        detail[series] = _paginate_okx_candles(conn, series, path, now, start_ts)
        log.info("backfill %s: %s rows upserted", series, detail[series])

    # Deribit funding: 30-day chunks (endpoint caps a response at ~744
    # hourly rows; 90-day chunks silently truncate -- verified 2026-12-19)
    total, t = 0, start_ts
    while t < now:
        end = min(t + 30 * 86400, now)
        rows = deribit("/api/v2/public/get_funding_rate_history"
                       "?instrument_name=BTC-PERPETUAL"
                       f"&start_timestamp={t * 1000}&end_timestamp={end * 1000}",
                       allow_empty=True)
        pts, _ = parse_deribit_funding(rows)
        total += upsert_points(conn, "deribit", "funding_1h", pts, now)
        t = end
        time.sleep(0.15)
    detail["deribit_funding_backfill"] = total
    return detail


def series_summary(conn):
    out = {}
    for venue, series, n, lo, hi in conn.execute(
            "SELECT venue, series, COUNT(*), MIN(ts), MAX(ts) "
            "FROM points GROUP BY venue, series ORDER BY 1,2"):
        out[f"{venue}/{series}"] = {"rows": n, "min_ts": lo, "max_ts": hi}
    out["okx/liq_events"] = {"rows": conn.execute(
        "SELECT COUNT(*) FROM liq_events").fetchone()[0]}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backfill", action="store_true",
                    help="deep history pull, then a forward pull")
    ap.add_argument("--db", default=str(DB_PATH))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    now = int(time.time())
    conn = sqlite3.connect(args.db)
    conn.execute("PRAGMA journal_mode=WAL")
    init_db(conn)
    cur = conn.execute("INSERT INTO runs(started_at) VALUES (?)", (now,))
    run_id = cur.lastrowid
    conn.commit()
    detail, ok = {}, True
    try:
        assert_proxy_env()
        if args.backfill:
            detail["backfill"] = collect_backfill(conn, now)
        detail["forward"] = collect_forward(conn, int(time.time()))
        errors = [k for k, v in detail["forward"].items()
                  if isinstance(v, dict) and "error" in v]
        # ok = the run completed; per-step errors are recorded, not fatal.
        # (Watchdog reads per-series freshness + step errors itself and
        # reports DEGRADED instead of folding them into OK; its recovery
        # trigger is throttled so a throttled venue is not hammered.)
        ok = True
        detail["errors"] = errors
    except Exception as e:  # noqa: BLE001
        ok = False
        detail["fatal"] = str(e)[:500]
        log.exception("collector run failed")
    finished = int(time.time())
    conn.execute("UPDATE runs SET finished_at=?, ok=?, detail=? WHERE id=?",
                 (finished, int(ok), json.dumps(detail), run_id))
    conn.commit()
    status = {"updated_ts": finished, "ok": ok, "backfill": args.backfill,
              "series": series_summary(conn), "last_detail": detail}
    STATUS_PATH.write_text(json.dumps(status, indent=1))
    conn.close()
    print(json.dumps({"ok": ok, "errors": detail.get("errors", []),
                      "series": status["series"]}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

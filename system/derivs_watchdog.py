#!/usr/bin/env python3
"""Watchdog for the tam-derivs-collector timer (OI/funding/basis, hourly).

Prints exactly one line:
  OK ...        timer active, last run fresh, every promised series
                inside its freshness threshold, no step errors
  DEGRADED ...  timer/run alive but a series is stale/missing or the
                last run had step errors (2026-12-19: ok:true hid a
                5h-stale hourly series behind fresh snapshots). One
                recovery run is triggered, throttled to 1 per 50 min
                so a throttled venue is not hammered every wake.
  RECOVERED ... timer/run was down or stale; watchdog restored it and a
                fresh collector run verified fully healthy
  DEGRADED ...  also printed when a recovery lands degraded (timer back,
                run advanced, but a step errored / a series is stale):
                collection is restored, so this is the silent-inside-
                its-bound state, not a failure (2026-12-27: printing
                FAILED here pinged Kass for a transient truncated pull
                with every series fresh, then the next wake printed
                DEGRADED for the identical state)
  FAILED ...    recovery attempted and did not land: no run advanced,
                the timer is still down, or the landed run failed

Freshness is verified against the SQLite DB itself (read-only), not
only the collector's status file -- self-report trust was the root
weakness in the 2026-12-19 incident (Claude critique, same day). A
middle-gap check (missing hours inside the last 72h span) runs too:
newest-point age alone misses holes.

Every run appends one line to data/derivs_watchdog.log. Stdlib only.
Recovery never touches collector code or database: it reinstalls the
systemd units from the in-project copies (system/tam-derivs-collector.*)
when missing/different, enables the timer, and triggers one collector
run immediately so the current hour is captured.
"""
import json
import shutil
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path("/home/hatch/workspace/trading-agent-muse")
STATUS = PROJECT / "data" / "derivs_status.json"
DB = PROJECT / "data" / "derivs.db"
LOG = PROJECT / "data" / "derivs_watchdog.log"
UNITS = ["tam-derivs-collector.service", "tam-derivs-collector.timer"]
STALE_SEC = 9000  # hourly cadence; 2.5h allows one missed hour + slack
# Per-series freshness (anchor: newest stored point ts). Hourly series
# store hour-start ts, so at HH:59 the newest legitimate point is
# (HH-1):00, age ~2h; 2.25h = period + runtime + margin.
HOURLY_MAX_AGE = 8100
FUNDING8H_MAX_AGE = 8 * 3600 + 8100
HOURLY_SERIES = ["okx/oi_swap_hourly", "okx/oi_ccy_hourly",
                 "okx/long_short_ratio", "okx/mark_candle_1h",
                 "okx/index_candle_1h", "okx/eth_btc_1h",
                 "deribit/funding_1h", "okx/snapshot", "deribit/snapshot"]
RECOVERY_THROTTLE_SEC = 3000
STATE = PROJECT / "data" / "derivs_watchdog_state.json"
VERIFY_SEC = 300


def log(line: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        with LOG.open("a") as f:
            f.write(f"{ts} {line}\n")
    except OSError:
        pass


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=120)


def timer_active() -> bool:
    try:
        return run(["systemctl", "is-active",
                    "tam-derivs-collector.timer"]).stdout.strip() == "active"
    except Exception:
        return False


def status_info():
    try:
        st = json.loads(STATUS.read_text())
        return time.time() - float(st["updated_ts"]), st
    except Exception:
        return None, None


def db_series(now=None):
    """Per-series truth from the DB (read-only): newest ts + missing
    hours inside the last-72h span. Returns {"error": ...} on failure
    so an unreadable DB degrades instead of false-OKing."""
    now = time.time() if now is None else now
    try:
        conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=5)
        conn.execute("PRAGMA busy_timeout=2000")
        out = {}
        for name in HOURLY_SERIES + ["okx/funding_rate_8h"]:
            venue, series = name.split("/", 1)
            mx = conn.execute(
                "SELECT MAX(ts) FROM points WHERE venue=? AND series=?",
                (venue, series)).fetchone()[0]
            missing = 0
            if name not in ("okx/snapshot", "deribit/snapshot",
                            "okx/funding_rate_8h"):
                lo, hi, n = conn.execute(
                    "SELECT MIN(ts), MAX(ts), COUNT(*) FROM points "
                    "WHERE venue=? AND series=? AND ts>?",
                    (venue, series, now - 72 * 3600)).fetchone()
                if lo is not None and hi is not None and n:
                    missing = int((hi - lo) // 3600 + 1 - n)
            out[name] = {"max_ts": mx, "missing_72h": missing}
        conn.close()
        return out
    except Exception as e:  # noqa: BLE001 - reported as degraded
        return {"error": str(e)[:200]}


def assess(st, now=None, db=None):
    """(state, why): ok / degraded / failed.

    Healthy means every promised output is fresh -- a live timer, a
    recent run and fresh snapshots are evidence for those items only.
    When db (db_series()) is given, the DB's newest ts is the truth:
    a status file claiming fresher than the DB is itself degraded.
    """
    now = time.time() if now is None else now
    if not st:
        return "failed", "status file missing/unreadable"
    try:
        age = now - float(st["updated_ts"])
    except Exception:
        return "failed", "status file missing/unreadable"
    if age > STALE_SEC:
        return "failed", f"last run stale ({age / 3600:.1f}h old)"
    if not st.get("ok"):
        return "failed", "last run reported not ok"
    series = st.get("series") or {}
    stale = []
    if db is not None and "error" in db:
        stale.append(f"db unreadable ({db['error']})")
        db = None
    for name, max_age in [(n, HOURLY_MAX_AGE) for n in HOURLY_SERIES] + \
            [("okx/funding_rate_8h", FUNDING8H_MAX_AGE)]:
        mx = (series.get(name) or {}).get("max_ts")
        if db is not None:
            db_mx = (db.get(name) or {}).get("max_ts")
            if db_mx is None:
                stale.append(f"{name} missing in db")
                continue
            if mx is not None and float(mx) - float(db_mx) > 3600:
                stale.append(f"{name} status ahead of db "
                             f"(status {float(mx):.0f} vs db {float(db_mx):.0f})")
            mx = db_mx
            missing = (db.get(name) or {}).get("missing_72h") or 0
            if missing >= 2:
                stale.append(f"{name} {missing} missing hours in last 72h")
        if mx is None:
            stale.append(f"{name} missing")
        elif now - float(mx) > max_age:
            stale.append(f"{name} newest "
                         f"{datetime.fromtimestamp(float(mx), timezone.utc):%H:%M}Z "
                         f"({(now - float(mx)) / 3600:.1f}h old)")
    errs = (st.get("last_detail") or {}).get("errors") or []
    if stale or errs:
        parts = []
        if stale:
            parts.append("stale series: " + "; ".join(stale))
        if errs:
            parts.append("step errors: " + ",".join(errs))
        return "degraded", (f"last run {age / 60:.0f}m ago but "
                            + " | ".join(parts))
    return "ok", f"last run {age / 60:.0f}m ago, all series fresh (db-verified)"


def recovery_outcome(state, advanced, timer_is_active):
    """Label for a recovery attempt, or None to keep waiting.

    Only a landed run settles it: ok -> RECOVERED, degraded with the
    timer back -> DEGRADED (collection restored; the degraded bound
    governs escalation), failed or timer still down -> FAILED.
    """
    if not advanced:
        return None
    if state == "ok" and timer_is_active:
        return "RECOVERED"
    if state == "degraded" and timer_is_active:
        return "DEGRADED"
    return "FAILED"


def healthy():
    age, st = status_info()
    if not timer_active():
        return False, "timer not active"
    state, why = assess(st, db=db_series())
    return state == "ok", why


def _last_recovery():
    try:
        return float(json.loads(STATE.read_text())["last_recovery_ts"])
    except Exception:
        return 0.0


def _mark_recovery():
    try:
        STATE.write_text(json.dumps({"last_recovery_ts": time.time()}))
    except OSError:
        pass


def main() -> int:
    ok, why = healthy()
    if ok:
        line = f"OK {why}"
        print(line)
        log(line)
        return 0
    _, st = status_info()
    state, _ = assess(st, db=db_series())
    if state == "degraded" and timer_active():
        # Alive but a promised output is stale/erroring. Trigger one
        # recovery run, throttled; report DEGRADED, never OK, and do
        # not hammer the venue on every 5-minute wake.
        if time.time() - _last_recovery() >= RECOVERY_THROTTLE_SEC:
            _mark_recovery()
            try:
                for unit in UNITS:
                    src = PROJECT / "system" / unit
                    dst = Path("/etc/systemd/system") / unit
                    if not dst.exists() or dst.read_bytes() != src.read_bytes():
                        shutil.copyfile(src, dst)
                run(["systemctl", "daemon-reload"])
                run(["systemctl", "start", "--no-block",
                     "tam-derivs-collector.service"])
                why += "; recovery run triggered"
            except Exception as e:  # noqa: BLE001
                why += f"; recovery trigger failed: {e}"
        line = f"DEGRADED {why}"
        print(line)
        log(line)
        return 0

    reasons, actions = why, []
    _, pre_st = status_info()
    pre_ts = float(pre_st["updated_ts"]) if pre_st else 0.0
    try:
        for unit in UNITS:
            src, dst = PROJECT / "system" / unit, Path("/etc/systemd/system") / unit
            if not dst.exists() or dst.read_bytes() != src.read_bytes():
                shutil.copyfile(src, dst)
                actions.append(f"{unit} reinstalled from project copy")
        if actions:
            run(["systemctl", "daemon-reload"])
        run(["systemctl", "enable", "--now", "tam-derivs-collector.timer"])
        actions.append("timer enabled")
        # Capture the current hour now. --no-block: a synchronous start
        # waits for the oneshot, which can exceed run()'s 120s timeout
        # when network steps retry (observed 2026-12-19: ~175s run,
        # watchdog reported FAILED while the service succeeded).
        # The verify loop below confirms completion via the status file.
        run(["systemctl", "start", "--no-block",
             "tam-derivs-collector.service"])
        actions.append("collector run triggered")
    except Exception as e:  # noqa: BLE001 - report, don't crash
        line = f"FAILED was: {reasons}; recovery error: {e}"
        print(line)
        log(line)
        return 1

    deadline = time.time() + VERIFY_SEC
    advanced = False
    while time.time() < deadline:
        _, now_st = status_info()
        advanced = bool(now_st) and float(now_st["updated_ts"]) > pre_ts
        state, why = assess(now_st, db=db_series())
        outcome = recovery_outcome(state, advanced, timer_active())
        if outcome == "RECOVERED":
            line = f"RECOVERED was: {reasons}; did: {'; '.join(actions)}; now: {why}"
            print(line)
            log(line)
            return 0
        if outcome == "DEGRADED":
            line = (f"DEGRADED was: {reasons}; did: {'; '.join(actions)}; "
                    f"now: {why}")
            print(line)
            log(line)
            return 0
        if outcome == "FAILED":
            break
        time.sleep(5)

    line = (f"FAILED was: {reasons}; did: {'; '.join(actions)}; "
            f"still: {why}; run_advanced={advanced}")
    print(line)
    log(line)
    return 1


if __name__ == "__main__":
    sys.exit(main())

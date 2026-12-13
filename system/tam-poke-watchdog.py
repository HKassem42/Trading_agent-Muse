#!/usr/bin/env python3
"""Watchdog for the tam-poke timer + live-state freshness.

Checks three things:
  1. live-state is fresh: feeds/heartbeat.json on
     raw.githubusercontent.com — generated_at < 2h old AND the newest
     book candle < 2h old;
  2. at least one writer is live: either the tam-poke.timer (installed
     from the in-project copy, active, last successful poke < 2h) or
     the local feed publisher (resume-local mode, timer stopped by
     design, last successful publish < 2h).

Prints exactly one line:
  OK ...        timer healthy and live-state fresh
  RECOVERED ... timer was down/stale; watchdog restored it and verified
  FAILED ...    recovery attempted but still not healthy, or live-state
                is stale (needs the main agent: Actions may be failing)

Every run appends one line to data/tam_poke_watchdog.log. Stdlib only.
Recovery never touches trading state: it reinstalls the systemd units
from the in-project copies (system/tam-poke.service/.timer) when
missing/different, enables the timer, and fires one immediate poke.
"""
import json
import shutil
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path("/home/hatch/workspace/trading-agent-muse")
LOG = PROJECT / "data" / "tam_poke_watchdog.log"
POKE_LOG = PROJECT / "logs" / "tam-poke.log"
SERVICE_SRC = PROJECT / "system" / "tam-poke.service"
TIMER_SRC = PROJECT / "system" / "tam-poke.timer"
SERVICE_DST = Path("/etc/systemd/system/tam-poke.service")
TIMER_DST = Path("/etc/systemd/system/tam-poke.timer")
HEARTBEAT_URL = (
    "https://api.github.com/repos/HKassem42/Trading_agent-Muse/"
    "contents/feeds/heartbeat.json?ref=live-state"
)
STALE_SEC = 2 * 3600
# Candle staleness is measured from candle CLOSE (start + 1h), not start:
# a healthy hourly cycle lands ~5-10 min after close, so age-from-start
# crosses any 2h threshold every hour in the :00-:08 window and false-
# alarms (2026-12-13 22:06Z FAILED while the 21:00Z candle was mid-run).
# 90 min after close = one full missed cycle + grace, still no false alarm.
CANDLE_STALE_SEC = 90 * 60
CANDLE_LEN_SEC = 3600
# Don't fire a recovery poke on top of a just-fired timer poke: the run
# is still in flight and the duplicate only queues behind concurrency.
POKE_DEDUP_SEC = 600
VERIFY_SEC = 120


def log(line: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        with LOG.open("a") as f:
            f.write(f"{ts} {line}\n")
    except OSError:
        pass


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=60)


def timer_active() -> bool:
    try:
        r = run(["systemctl", "is-active", "tam-poke.timer"])
        return r.stdout.strip() == "active"
    except Exception:
        return False


def units_ok() -> bool:
    try:
        return (
            SERVICE_DST.exists()
            and SERVICE_DST.read_bytes() == SERVICE_SRC.read_bytes()
            and TIMER_DST.exists()
            and TIMER_DST.read_bytes() == TIMER_SRC.read_bytes()
        )
    except Exception:
        return False


def last_poke_age():
    """Seconds since the last 'OK poke' line, or None if unknown."""
    try:
        lines = POKE_LOG.read_text().splitlines()
    except Exception:
        return None
    for line in reversed(lines):
        if "OK poke" in line:
            try:
                ts = datetime.strptime(line.split()[0], "%Y-%m-%dT%H:%M:%SZ")
                return time.time() - ts.replace(tzinfo=timezone.utc).timestamp()
            except Exception:
                return None
    return None


def heartbeat_age():
    """Seconds since live-state heartbeat generated_at, or None."""
    try:
        # API contents endpoint, not raw.githubusercontent: the raw CDN
        # served a ~35-min-old heartbeat on 2026-12-13, making a healthy
        # writer look stale. ~12 req/hr at 5-min cadence, under the
        # unauthenticated limit.
        req = urllib.request.Request(
            HEARTBEAT_URL, headers={"Accept": "application/vnd.github.raw"}
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            hb = json.loads(r.read().decode())
        ts = datetime.strptime(hb["generated_at"], "%Y-%m-%dT%H:%M:%S+00:00")
        return time.time() - ts.replace(tzinfo=timezone.utc).timestamp(), hb
    except Exception:
        return None, None


def last_publish_age():
    """Seconds since the last 'OK published' line, or None if unknown."""
    pub_log = PROJECT / "data" / "tam_publish_feeds.log"
    try:
        lines = pub_log.read_text().splitlines()
    except Exception:
        return None
    for line in reversed(lines):
        if "OK published" in line:
            try:
                ts = datetime.strptime(line.split()[0], "%Y-%m-%dT%H:%M:%SZ")
                return time.time() - ts.replace(tzinfo=timezone.utc).timestamp()
            except Exception:
                return None
    return None


def heartbeat_state():
    """Return (hb_age, candle_age, hb) with None on any failure."""
    hb_age, hb = heartbeat_age()
    if hb_age is None:
        return None, None, None
    try:
        newest = max(b["last_candle"] for b in hb["books"].values())
        candle_age = time.time() - datetime.strptime(
            newest, "%Y-%m-%dT%H:%M:%S"
        ).replace(tzinfo=timezone.utc).timestamp()
    except Exception:
        return hb_age, None, hb
    return hb_age, candle_age, hb


def healthy():
    """Healthy = live-state fresh AND at least one writer active.

    Two writer regimes: the Actions poke timer, or the local feed
    publisher (resume-local mode, timer stopped by design). The
    heartbeat's generated_at refreshes on every publisher run, so the
    newest book candle is checked too — a dead engine must not hide
    behind a freshly rewritten heartbeat.
    """
    hb_age, candle_age, hb = heartbeat_state()
    if hb_age is None:
        return False, "live-state heartbeat unreadable"
    if hb_age > STALE_SEC:
        return False, f"live-state heartbeat stale ({hb_age:.0f}s old)"
    if candle_age is None:
        return False, "heartbeat books unreadable"
    candle_close_age = candle_age - CANDLE_LEN_SEC
    if candle_close_age > CANDLE_STALE_SEC:
        return False, (
            f"newest book candle stale ({candle_close_age:.0f}s since close)"
        )
    newest = max(b["last_candle"] for b in hb["books"].values())
    poke_age = last_poke_age()
    poke_ok = (
        units_ok() and timer_active() and poke_age is not None
        and poke_age <= STALE_SEC
    )
    pub_age = last_publish_age()
    pub_ok = pub_age is not None and pub_age <= STALE_SEC
    if poke_ok:
        return True, (
            f"poke timer active, last poke {poke_age:.0f}s ago, "
            f"heartbeat {hb_age:.0f}s old, newest candle {newest}, "
            f"training max_run={hb['training']['max_run_id']}"
        )
    if pub_ok:
        return True, (
            f"local publisher active (timer stopped by design), "
            f"last publish {pub_age:.0f}s ago, "
            f"heartbeat {hb_age:.0f}s old, newest candle {newest}, "
            f"training max_run={hb['training']['max_run_id']}"
        )
    if pub_age is not None:
        return False, (
            f"no live writer: last poke {poke_age if poke_age is not None else 'never'}s "
            f"ago, last publish {pub_age:.0f}s ago, heartbeat {hb_age:.0f}s old"
        )
    return False, (
        f"poke timer down (units_ok={units_ok()}, active={timer_active()}, "
        f"last poke {poke_age if poke_age is not None else 'never'}s ago); "
        f"heartbeat {hb_age:.0f}s old"
    )


def main() -> int:
    ok, why = healthy()
    if ok:
        line = f"OK {why}"
        print(line)
        log(line)
        return 0

    reasons = why
    # In local-publisher regime (recent publish activity) the timer is
    # stopped BY DESIGN — never restart it here, that would make two
    # writers. Only the heartbeat being stale with a live publisher
    # means the publisher itself is failing to land feeds: unrecoverable
    # from here, report it.
    pub_age = last_publish_age()
    if pub_age is not None and pub_age <= STALE_SEC:
        line = (f"FAILED was: {reasons}; local publisher regime — "
                f"not touching the stopped timer; publisher is live but "
                f"live-state is not advancing")
        print(line)
        log(line)
        return 1
    actions = []
    try:
        if not units_ok():
            shutil.copyfile(SERVICE_SRC, SERVICE_DST)
            shutil.copyfile(TIMER_SRC, TIMER_DST)
            actions.append("units reinstalled from project copies")
            run(["systemctl", "daemon-reload"])
        run(["systemctl", "enable", "tam-poke.timer"])
        if timer_active():
            actions.append("timer already active")
        else:
            run(["systemctl", "start", "tam-poke.timer"])
            actions.append("timer started")
        poke_age = last_poke_age()
        if poke_age is not None and poke_age < POKE_DEDUP_SEC:
            actions.append(
                f"immediate poke skipped (last poke {poke_age:.0f}s ago, "
                "run likely in flight)"
            )
        else:
            run(["systemctl", "start", "tam-poke.service"])
            actions.append("one immediate poke fired")
    except Exception as e:  # noqa: BLE001 - report, don't crash
        line = f"FAILED was: {reasons}; recovery error: {e}"
        print(line)
        log(line)
        return 1

    deadline = time.time() + VERIFY_SEC
    while time.time() < deadline:
        ok, why = healthy()
        if ok:
            line = f"RECOVERED was: {reasons}; did: {'; '.join(actions)}; now: {why}"
            print(line)
            log(line)
            return 0
        time.sleep(10)

    line = (f"FAILED was: {reasons}; did: {'; '.join(actions)}; "
            f"still: {why}")
    print(line)
    log(line)
    return 1


if __name__ == "__main__":
    sys.exit(main())

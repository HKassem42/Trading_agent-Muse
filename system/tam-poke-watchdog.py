#!/usr/bin/env python3
"""Watchdog for the tam-poke timer + live-state freshness.

Checks three things:
  1. live-state is fresh: feeds/heartbeat.json — generated_at < 2h old
     AND the newest book candle < 90 min past its close;
  2. at least one writer is live: either the tam-poke.timer (installed
     from the in-project copy, active, last successful poke < 2h) or
     the local feed publisher (resume-local mode, timer stopped by
     design, last successful publish < 2h).

Heartbeat source: raw.githubusercontent.com with a cache-busting query
(cache miss = fresh origin copy, no rate limit). The unauthenticated
api.github.com contents endpoint used before has a 60 req/hr limit
shared by everything on this machine; it ran dry on 2026-12-14 and the
watchdog went blind ("heartbeat unreadable" FAILEDs while trading was
fine). If the raw copy looks stale or unreadable, it is cross-checked
against a git fetch of live-state over SSH before anything is declared
stale — that guards the raw CDN serving an old copy (2026-12-13).

If the heartbeat is unreadable from both sources but the timer is
active with a recent poke, that is watchdog blindness, not writer
failure: report OK with a note (unknown), bounded — blindness lasting
over 60 min escalates to FAILED. Likewise a recovery whose result
cannot be verified inside the wake budget reports RECOVERED
(verification pending) for up to 30 min of continuous bad state, then
FAILED. A wake never runs longer than ~28s (hard deadline; every
subprocess/network call is timeout-bounded by the remaining budget).

Prints exactly one line:
  OK ...        timer healthy and live-state fresh (or unknown, noted)
  RECOVERED ... timer was down/stale; watchdog restored it
  FAILED ...    recovery attempted but still not healthy, or live-state
                is stale (needs the main agent: Actions may be failing)

Every run appends one line to data/tam_poke_watchdog.log. Stdlib only.
Recovery never touches trading state: it reinstalls the systemd units
from the in-project copies (system/tam-poke.service/.timer) when
missing/different, enables the timer, and fires one immediate poke.
"""
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path("/home/hatch/workspace/trading-agent-muse")
LOG = Path(os.environ.get(
    "TAM_POKE_WATCHDOG_LOG", PROJECT / "data" / "tam_poke_watchdog.log"))
STATE = Path(os.environ.get(
    "TAM_POKE_WATCHDOG_STATE",
    PROJECT / "data" / "tam_poke_watchdog_state.json"))
POKE_LOG = PROJECT / "logs" / "tam-poke.log"
SERVICE_SRC = PROJECT / "system" / "tam-poke.service"
TIMER_SRC = PROJECT / "system" / "tam-poke.timer"
SERVICE_DST = Path("/etc/systemd/system/tam-poke.service")
TIMER_DST = Path("/etc/systemd/system/tam-poke.timer")
HEARTBEAT_RAW_URL = os.environ.get(
    "TAM_POKE_HEARTBEAT_RAW_URL",
    "https://raw.githubusercontent.com/HKassem42/Trading_agent-Muse/"
    "live-state/feeds/heartbeat.json",
)
GIT_URL = "git@github.com:HKassem42/Trading_agent-Muse.git"
GIT_BARE = PROJECT / "data" / ".poke-watchdog.git"
SSH_KEY = "/home/hatch/.ssh/id_ed25519"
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
# Hard wake budget: no wake hangs past this, whatever the network does.
WAKE_BUDGET_SEC = 28
# Blindness (heartbeat unreadable, timer healthy) is OK-with-note only
# this long; past it the watchdog itself needs attention.
UNREADABLE_OK_SEC = 3600
# A recovery that cannot be verified in-wake stays RECOVERED-pending
# only while the continuous bad state is younger than this.
PENDING_OK_SEC = 1800

START = time.time()
DEADLINE = START + WAKE_BUDGET_SEC


def remaining() -> float:
    return DEADLINE - time.time()


def log(line: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        with LOG.open("a") as f:
            f.write(f"{ts} {line}\n")
    except OSError:
        pass


def load_state() -> dict:
    try:
        return json.loads(STATE.read_text())
    except Exception:
        return {}


def save_state(state: dict) -> None:
    try:
        STATE.write_text(json.dumps(state))
    except OSError:
        pass


def run(cmd, timeout=5, env=None):
    """subprocess.run with a hard timeout that kills the whole group.

    Plain subprocess.run(timeout=) kills only the direct child — a
    timed-out git fetch left its ssh grandchild running and a stale
    shallow.lock behind (2026-12-14). Own session + killpg fixes both.
    """
    import signal
    timeout = max(1.0, min(timeout, remaining()))
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, env=env,
                            start_new_session=True)
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
        proc.communicate()
        raise
    return subprocess.CompletedProcess(cmd, proc.returncode, out, err)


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


def last_log_age(path: Path, marker: str):
    """Seconds since the last line containing marker, or None."""
    try:
        lines = path.read_text().splitlines()
    except Exception:
        return None
    for line in reversed(lines):
        if marker in line:
            try:
                ts = datetime.strptime(line.split()[0], "%Y-%m-%dT%H:%M:%SZ")
                return time.time() - ts.replace(
                    tzinfo=timezone.utc).timestamp()
            except Exception:
                return None
    return None


def last_poke_age():
    return last_log_age(POKE_LOG, "OK poke")


def last_publish_age():
    return last_log_age(PROJECT / "data" / "tam_publish_feeds.log",
                        "OK published")


def parse_hb(raw: bytes):
    hb = json.loads(raw.decode())
    gen = datetime.fromisoformat(hb["generated_at"]).timestamp()
    newest = max(b["last_candle"] for b in hb["books"].values())
    candle_ts = datetime.strptime(
        newest, "%Y-%m-%dT%H:%M:%S").replace(
        tzinfo=timezone.utc).timestamp()
    return hb, gen, newest, candle_ts


def heartbeat_raw():
    """Heartbeat via cache-busted raw CDN, or None."""
    try:
        url = f"{HEARTBEAT_RAW_URL}?cb={int(time.time())}-{os.getpid()}"
        req = urllib.request.Request(url, headers={"Cache-Control": "no-cache"})
        with urllib.request.urlopen(
                req, timeout=max(1.0, min(8.0, remaining()))) as r:
            return parse_hb(r.read())
    except Exception:
        return None


def heartbeat_git():
    """Heartbeat via git fetch of live-state over SSH, or None.

    Rate-limit-free and authoritative; slow (SSH), so only used to
    cross-check a stale/unreadable raw copy. Own bare repo so it never
    touches the backup/poke clones.
    """
    if os.environ.get("TAM_POKE_DISABLE_GIT"):
        return None
    env = dict(os.environ)
    env["GIT_SSH_COMMAND"] = (
        f"ssh -i {SSH_KEY} -o IdentitiesOnly=yes "
        "-o StrictHostKeyChecking=accept-new -o BatchMode=yes "
        "-o ConnectTimeout=5")
    env["GIT_TERMINAL_PROMPT"] = "0"
    try:
        if not (GIT_BARE / "HEAD").exists():
            GIT_BARE.parent.mkdir(parents=True, exist_ok=True)
            run(["git", "init", "--bare", "-q", str(GIT_BARE)], env=env)
        # A fetch killed mid-flight can leave lock files; wakes are
        # 5 min apart and bounded to 28s, so a lock older than 120s
        # is stale, never a live concurrent fetch.
        for lock in GIT_BARE.glob("*.lock"):
            try:
                if time.time() - lock.stat().st_mtime > 120:
                    lock.unlink()
            except OSError:
                pass
        run(["git", "-C", str(GIT_BARE), "fetch", "-q", "--depth=1",
             GIT_URL, "live-state"], timeout=24, env=env)
        r = run(["git", "-C", str(GIT_BARE), "show",
                 "FETCH_HEAD:feeds/heartbeat.json"], env=env)
        if r.returncode != 0:
            return None
        return parse_hb(r.stdout.encode())
    except Exception:
        return None


def heartbeat_state(allow_git=True):
    """(hb, hb_age, candle_close_age, newest) or (None,)*4.

    Raw first; git cross-check only when raw is unreadable or looks
    stale, and only while the wake budget allows it.
    """
    got = heartbeat_raw()
    now = time.time()
    fresh = (
        got is not None
        and now - got[1] <= STALE_SEC
        and now - got[3] - CANDLE_LEN_SEC <= CANDLE_STALE_SEC
    )
    if not fresh and allow_git and remaining() > 6:
        alt = heartbeat_git()
        if alt is not None and (got is None or alt[1] > got[1]):
            got = alt
    if got is None:
        return None, None, None, None
    hb, gen, newest, candle_ts = got
    now = time.time()
    return hb, now - gen, now - candle_ts - CANDLE_LEN_SEC, newest


def healthy(allow_git=True):
    """(ok, why, kind); kind: ok/unreadable/stale/writer.

    Healthy = live-state fresh AND at least one writer active (Actions
    poke timer, or local publisher in resume-local mode). The newest
    book candle is checked too — a dead engine must not hide behind a
    freshly rewritten heartbeat.
    """
    hb, hb_age, candle_close_age, newest = heartbeat_state(allow_git)
    if hb is None:
        return False, "live-state heartbeat unreadable", "unreadable"
    if hb_age > STALE_SEC:
        return False, f"live-state heartbeat stale ({hb_age:.0f}s old)", "stale"
    if candle_close_age > CANDLE_STALE_SEC:
        return False, (
            f"newest book candle stale ({candle_close_age:.0f}s since close)"
        ), "stale"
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
        ), "ok"
    if pub_ok:
        return True, (
            f"local publisher active (timer stopped by design), "
            f"last publish {pub_age:.0f}s ago, "
            f"heartbeat {hb_age:.0f}s old, newest candle {newest}, "
            f"training max_run={hb['training']['max_run_id']}"
        ), "ok"
    if pub_age is not None:
        return False, (
            f"no live writer: last poke "
            f"{poke_age if poke_age is not None else 'never'}s ago, "
            f"last publish {pub_age:.0f}s ago, heartbeat {hb_age:.0f}s old"
        ), "writer"
    return False, (
        f"poke timer down (units_ok={units_ok()}, active={timer_active()}, "
        f"last poke {poke_age if poke_age is not None else 'never'}s ago); "
        f"heartbeat {hb_age:.0f}s old"
    ), "writer"


def main() -> int:
    state = load_state()
    now = time.time()
    ok, why, kind = healthy()
    if ok:
        save_state({})
        line = f"OK {why}"
        print(line)
        log(line)
        return 0

    # Blindness is not writer failure: heartbeat unreadable but timer
    # active with a recent poke -> OK with a note, bounded to 60 min.
    if kind == "unreadable":
        since = state.get("unreadable_since") or now
        state["unreadable_since"] = since
        poke_age = last_poke_age()
        if (units_ok() and timer_active() and poke_age is not None
                and poke_age <= STALE_SEC
                and now - since < UNREADABLE_OK_SEC):
            save_state(state)
            line = (
                f"OK heartbeat unreadable (unknown; blind "
                f"{now - since:.0f}s), poke timer active, "
                f"last poke {poke_age:.0f}s ago"
            )
            print(line)
            log(line)
            return 0
    else:
        state.pop("unreadable_since", None)

    # Escalation clock starts when the bad state began, including any
    # preceding blindness period — not when recovery first ran.
    bad_since = state.get("bad_since") or state.get("unreadable_since") or now
    state["bad_since"] = bad_since
    save_state(state)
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
    fired = False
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
            # --no-block: the oneshot poke takes ~15s of git work; the
            # wake must not wait on it.
            run(["systemctl", "start", "--no-block", "tam-poke.service"])
            actions.append("one immediate poke fired")
            fired = True
    except Exception as e:  # noqa: BLE001 - report, don't crash
        line = f"FAILED was: {reasons}; recovery error: {e}"
        print(line)
        log(line)
        return 1

    # Verify inside the remaining wake budget (raw only — fast), but
    # don't burn the whole budget polling: 12s is enough to catch a
    # landing run or a transient read failure.
    verify_deadline = min(DEADLINE, time.time() + 12)
    while time.time() < verify_deadline and remaining() > 4:
        ok, why, kind = healthy(allow_git=False)
        if ok:
            save_state({})
            line = (f"RECOVERED was: {reasons}; "
                    f"did: {'; '.join(actions)}; now: {why}")
            print(line)
            log(line)
            return 0
        time.sleep(min(3, max(0.5, verify_deadline - time.time())))

    # Not verified in-wake. If the writer machinery is restored and a
    # poke is in flight, this is pending, not failed — bounded by the
    # continuous bad-state age so a real outage still escalates.
    poke_age = last_poke_age()
    poke_in_flight = fired or (
        poke_age is not None and poke_age < POKE_DEDUP_SEC)
    if (timer_active() and poke_in_flight
            and time.time() - bad_since < PENDING_OK_SEC):
        line = (f"RECOVERED was: {reasons}; did: {'; '.join(actions)}; "
                f"verification pending (bad {time.time() - bad_since:.0f}s, "
                f"next wake rechecks)")
        print(line)
        log(line)
        return 0

    line = (f"FAILED was: {reasons}; did: {'; '.join(actions)}; "
            f"still: {why}")
    print(line)
    log(line)
    return 1


if __name__ == "__main__":
    sys.exit(main())

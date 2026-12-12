#!/usr/bin/env python3
"""Local feed publisher — resume-local-control support.

While the LOCAL loops are the writer (Actions stopped), regenerate every
dashboard feed from the LOCAL databases and commit them to the
live-state branch, so the desks (which fetch feeds/live-state) stay
live. Run by a Muse cron every 15 minutes in resume-local mode only.

Single-writer discipline: REFUSES to run while the tam-poke.timer is
active — the Actions engine and this publisher must never both write
live-state. Stop the poke timer first (see
goals/tradingagent-muse-learning-trading-bot/hidden_files/resume_local_control.md).

Prints exactly one line: OK ... / FAILED ... . Stdlib + the project's
own feeds module (scripts/autonomous/feeds.py) only.
"""
import json
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path("/home/hatch/workspace/trading-agent-muse")
REPO = Path("/home/hatch/workspace/github-backup/repo")
PUBLISH_WT = Path("/home/hatch/workspace/github-backup/live-state-publish")
LOG = PROJECT / "data" / "tam_publish_feeds.log"
BRANCH = "live-state"

sys.path.insert(0, str(PROJECT / "scripts" / "autonomous"))
import feeds as feeds_mod  # noqa: E402


def log(line: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        with LOG.open("a") as f:
            f.write(f"{ts} {line}\n")
    except OSError:
        pass


def run(cmd, cwd=None, env=None):
    import os
    e = {**os.environ}
    e["GIT_SSH_COMMAND"] = (
        "ssh -i /home/hatch/.ssh/id_ed25519 "
        "-o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new"
    )
    if env:
        e.update(env)
    return subprocess.run(cmd, cwd=cwd, env=e, capture_output=True, text=True, timeout=300)


def timer_active() -> bool:
    try:
        r = run(["systemctl", "is-active", "tam-poke.timer"])
        return r.stdout.strip() == "active"
    except Exception:
        return False


def main() -> int:
    if timer_active():
        line = "FAILED poke timer is active — refusing to publish (two writers)"
        print(line)
        log(line)
        return 1
    try:
        if not (PUBLISH_WT / ".git").exists():
            r = run(["git", "-C", str(REPO), "worktree", "add",
                     str(PUBLISH_WT), BRANCH])
            if r.returncode != 0:
                line = f"FAILED worktree add: {(r.stderr or '').strip()[-300:]}"
                print(line)
                log(line)
                return 1
        r = run(["git", "-C", str(PUBLISH_WT), "pull", "--rebase",
                 "origin", BRANCH])
        if r.returncode != 0:
            line = f"FAILED pull --rebase live-state: {(r.stderr or '').strip()[-300:]}"
            print(line)
            log(line)
            return 1
        with tempfile.TemporaryDirectory() as tmp:
            tmp_feeds = Path(tmp) / "feeds"
            results = feeds_mod.generate_feeds(PROJECT, tmp_feeds)
            failed = [n for n, v in results.items() if not v["ok"]]
            if failed:
                line = f"FAILED feed generation: {failed}"
                print(line)
                log(line)
                return 1
            hb = feeds_mod.write_heartbeat(PROJECT, tmp_feeds, "local", None)
            # Copy generated feeds into the publish worktree.
            for src in tmp_feeds.rglob("*.json"):
                rel = src.relative_to(tmp_feeds)
                dst = PUBLISH_WT / "feeds" / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(src.read_bytes())
        r = run(["git", "-C", str(PUBLISH_WT), "add", "-A"])
        r = run(["git", "-C", str(PUBLISH_WT), "diff", "--cached", "--quiet"])
        if r.returncode == 0:
            line = "OK feeds unchanged — nothing to commit"
            print(line)
            log(line)
            return 0
        r = run(["git", "-C", str(PUBLISH_WT), "commit", "-m",
                 f"local feed publish ({datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')})"])
        if r.returncode != 0:
            line = f"FAILED commit: {(r.stderr or '').strip()[-300:]}"
            print(line)
            log(line)
            return 1
        for i in range(1, 6):
            r = run(["git", "-C", str(PUBLISH_WT), "pull", "--rebase",
                     "origin", BRANCH])
            r2 = run(["git", "-C", str(PUBLISH_WT), "push",
                      "origin", f"HEAD:{BRANCH}"])
            if r.returncode == 0 and r2.returncode == 0:
                hb_books = hb["books"]
                newest = max(b["last_candle"] for b in hb_books.values())
                line = f"OK published feeds to live-state (newest candle {newest})"
                print(line)
                log(line)
                return 0
            time.sleep(5)
        line = "FAILED push after 5 attempts"
        print(line)
        log(line)
        return 1
    except Exception as e:  # noqa: BLE001 - report, don't crash
        line = f"FAILED {e}"
        print(line)
        log(line)
        return 1


if __name__ == "__main__":
    sys.exit(main())

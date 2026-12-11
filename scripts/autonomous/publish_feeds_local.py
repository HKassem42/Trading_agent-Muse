#!/usr/bin/env python3
"""Local feed publisher (resume-local mode writer).

Publishes dashboard feeds generated from the LOCAL databases to the
live-state branch, so the desks (which fetch feeds client-side) stay
fresh when local control resumes and the Actions poke timer is stopped.

Writer discipline (single writer, always):
  - Refuses to run while tam-poke.timer is active. In resume-local
    mode the timer is stopped BY DESIGN; if it is active, Actions is
    the writer and this script must not touch live-state.
  - Runs as a systemd oneshot (system/tam-publish.service, every 15
    min via system/tam-publish.timer) while local control is in force,
    or by hand for a one-off publish.
  - Every run appends one line to data/tam_publish_feeds.log
    ("OK published <ts>" / "FAILED ..."), which
    system/tam-poke-watchdog.py reads to tell which writer is live.

Feeds are generated with scripts/autonomous/feeds.py (the same
builders the Actions engine runs) and written with heartbeat mode
"local", so the heartbeat itself says who wrote the feeds. The script
only ever touches the feeds/ tree of its --repo checkout — never the
state databases or any other file. Stdlib only.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import feeds  # noqa: E402

KEY = Path.home() / ".ssh" / "id_ed25519"
GIT_SSH = (
    f"ssh -i {KEY} -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new"
)


def _utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _timer_active() -> bool:
    """True when the Actions poke timer is running (Actions is writer)."""
    try:
        r = subprocess.run(
            ["systemctl", "is-active", "tam-poke.timer"],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except Exception:
        return False
    return r.stdout.strip() == "active"


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["GIT_SSH_COMMAND"] = GIT_SSH
    # The publisher runs unattended (systemd); never depend on a
    # configured git identity for its commits.
    env.setdefault("GIT_AUTHOR_NAME", "Muse Backup")
    env.setdefault("GIT_AUTHOR_EMAIL", "muse-backup@muse.ai")
    env.setdefault("GIT_COMMITTER_NAME", "Muse Backup")
    env.setdefault("GIT_COMMITTER_EMAIL", "muse-backup@muse.ai")
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
    )


def _log(root: Path, line: str) -> None:
    log_path = root / "data" / "tam_publish_feeds.log"
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a") as f:
            f.write(f"{_utcnow()} {line}\n")
    except OSError:
        pass


def publish(
    root: Path,
    repo: Path,
    branch: str = "live-state",
    groups: tuple[str, ...] | None = None,
    feeds_dir: Path | None = None,
    dry_run: bool = False,
) -> int:
    """Publish one set of feeds to the state branch. Returns an exit code."""
    root, repo = Path(root), Path(repo)
    if _timer_active():
        _log(root, "REFUSED tam-poke.timer active (Actions is the writer)")
        print("REFUSED: tam-poke.timer is active — Actions is the writer.",
              file=sys.stderr)
        return 2
    if not (repo / ".git").exists():
        _log(root, f"FAILED repo {repo} is not a git checkout")
        print(f"FAILED: {repo} is not a git checkout", file=sys.stderr)
        return 1
    cur = _git(repo, "rev-parse", "--abbrev-ref", "HEAD")
    if cur.stdout.strip() != branch:
        _log(root, f"FAILED repo is on {cur.stdout.strip()!r}, want {branch!r}")
        print(f"FAILED: repo is on {cur.stdout.strip()!r}, want {branch!r}",
              file=sys.stderr)
        return 1
    if _git(repo, "fetch", "--quiet", "origin", branch).returncode != 0:
        _log(root, f"FAILED fetch origin {branch}")
        print(f"FAILED: fetch origin {branch}", file=sys.stderr)
        return 1
    if _git(repo, "reset", "--hard", f"origin/{branch}").returncode != 0:
        _log(root, f"FAILED reset to origin/{branch}")
        print(f"FAILED: reset to origin/{branch}", file=sys.stderr)
        return 1

    tmp = None
    try:
        if feeds_dir is None:
            tmp = Path(tempfile.mkdtemp(prefix="tam-feeds-"))
            results = feeds.generate_feeds(root, tmp, groups)
            feeds.write_heartbeat(root, tmp, "local")
            failed = [k for k, v in results.items() if not v["ok"]]
            src = tmp
        else:
            failed = []
            src = Path(feeds_dir)
    except Exception as exc:
        _log(root, f"FAILED feed generation: {exc}")
        print(f"FAILED: feed generation: {exc}", file=sys.stderr)
        return 1

    if dry_run:
        print(f"DRY-RUN: would publish {src} -> {repo}/feeds "
              f"(failed feeds: {failed or 'none'})")
        return 1 if failed else 0

    target = repo / "feeds"
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(src, target)
    if _git(repo, "add", "-A", "feeds").returncode != 0:
        _log(root, "FAILED git add feeds")
        print("FAILED: git add feeds", file=sys.stderr)
        return 1
    if _git(repo, "diff", "--cached", "--quiet").returncode == 0:
        _log(root, "OK published (unchanged)")
        print("OK published (unchanged)")
        return 1 if failed else 0
    msg = f"local publish {_utcnow()}"
    if _git(repo, "commit", "-m", msg).returncode != 0:
        _log(root, "FAILED git commit")
        print("FAILED: git commit", file=sys.stderr)
        return 1
    for i in range(1, 6):
        pulled = _git(repo, "pull", "--rebase", "origin", branch)
        pushed = _git(repo, "push", "origin", f"HEAD:{branch}")
        if pulled.returncode == 0 and pushed.returncode == 0:
            break
        if i == 5:
            _log(root, "FAILED state push after 5 attempts")
            print("FAILED: state push after 5 attempts", file=sys.stderr)
            return 1
    if failed:
        _log(root, f"FAILED published with failed feeds: {'; '.join(failed)}")
        print(f"FAILED: published with failed feeds: {'; '.join(failed)}",
              file=sys.stderr)
        return 1
    _log(root, "OK published")
    print("OK published")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--repo", default=str(
        Path.home() / "workspace" / "github-backup" / "live-state"))
    parser.add_argument("--branch", default="live-state")
    parser.add_argument("--groups", default=None,
                        help="comma-separated feed groups (default: all)")
    parser.add_argument("--feeds-dir", default=None,
                        help="publish this pre-generated feeds dir (test hook)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    groups = tuple(args.groups.split(",")) if args.groups else None
    return publish(
        Path(args.root),
        Path(args.repo),
        branch=args.branch,
        groups=groups,
        feeds_dir=Path(args.feeds_dir) if args.feeds_dir else None,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    raise SystemExit(main())

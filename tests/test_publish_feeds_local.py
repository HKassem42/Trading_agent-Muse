"""Local feed publisher: timer refusal + git publish flow.

The publisher is the resume-local writer: it must REFUSE while the
poke timer is active (two writers are never allowed) and must publish
a pre-generated feeds tree to the live-state branch with a log line
the watchdog can read. Feed generation itself is covered by
test_botday.py and the shadow runs; here the feeds dir is a fixture
so the test needs no network and no engine.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "autonomous"))

import publish_feeds_local as pub


def _fake_systemctl(tmp_path: Path, state: str) -> Path:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    script = bin_dir / "systemctl"
    script.write_text(f"#!/bin/sh\necho {state}\n")
    script.chmod(0o755)
    return bin_dir


def _git(*args: str, cwd: Path | None = None, env: dict | None = None) -> str:
    full_env = dict(os.environ)
    full_env.update({
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@test",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@test",
    })
    if env:
        full_env.update(env)
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True,
                       text=True, env=full_env)
    assert r.returncode == 0, f"git {args} failed: {r.stderr}"
    return r.stdout


def _seed_remote(tmp_path: Path) -> tuple[Path, Path]:
    """Bare remote with a live-state branch + a clone on live-state."""
    remote = tmp_path / "remote.git"
    _git("init", "--bare", str(remote))
    seed = tmp_path / "seed"
    _git("clone", "--quiet", str(remote), str(seed))
    _git("checkout", "-b", "live-state", cwd=seed)
    (seed / "feeds").mkdir()
    (seed / "feeds" / "heartbeat.json").write_text('{"mode": "shadow"}')
    _git("add", "-A", cwd=seed)
    _git("commit", "-m", "seed live-state", cwd=seed)
    _git("push", "origin", "live-state", cwd=seed)
    repo = tmp_path / "repo"
    _git("clone", "--quiet", "--branch", "live-state", str(remote), str(repo))
    return remote, repo


def test_refuses_while_poke_timer_active(tmp_path, monkeypatch):
    bin_dir = _fake_systemctl(tmp_path, "active")
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    root = tmp_path / "root"
    (root / "data").mkdir(parents=True)
    rc = pub.publish(root, tmp_path / "nope")
    assert rc == 2
    assert "OK published" not in (root / "data" / "tam_publish_feeds.log").read_text()


def test_publishes_feeds_tree_to_live_state(tmp_path, monkeypatch):
    bin_dir = _fake_systemctl(tmp_path, "inactive")
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    remote, repo = _seed_remote(tmp_path)
    root = tmp_path / "root"
    (root / "data").mkdir(parents=True)
    feeds_dir = tmp_path / "feeds"
    (feeds_dir / "master").mkdir(parents=True)
    (feeds_dir / "master" / "botday.json").write_text(
        json.dumps({"total": 4, "books": {"1": 3}}))
    (feeds_dir / "heartbeat.json").write_text(
        json.dumps({"mode": "local", "generated_at": "2026-12-05T10:00:00Z"}))
    rc = pub.publish(root, repo, feeds_dir=feeds_dir)
    assert rc == 0
    assert "OK published" in (root / "data" / "tam_publish_feeds.log").read_text()
    shown = _git("--git-dir", str(remote), "show", "live-state:feeds/master/botday.json")
    assert json.loads(shown)["total"] == 4
    shown_hb = _git("--git-dir", str(remote), "show", "live-state:feeds/heartbeat.json")
    assert json.loads(shown_hb)["mode"] == "local"


def test_refuses_wrong_branch(tmp_path, monkeypatch):
    bin_dir = _fake_systemctl(tmp_path, "inactive")
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    remote, repo = _seed_remote(tmp_path)
    _git("checkout", "-b", "other", cwd=repo)
    root = tmp_path / "root"
    (root / "data").mkdir(parents=True)
    rc = pub.publish(root, repo, feeds_dir=tmp_path)
    assert rc == 1

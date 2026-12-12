"""Autonomous nightly retrain runner (GitHub Actions).

Runs the project's nightly pipeline UNMODIFIED:

    python -m src.training.nightly

with the promotion lock FORCED on: TAM_PROMOTION_LOCK is set to "1" for
the pipeline no matter what the ambient environment says, and if the
ambient environment explicitly tries to lift the lock ("0") this runner
refuses to run at all. Passing challengers are therefore recorded as
PENDING in data/training.db and the lab champion files are never
replaced. As a second line of defense the runner hashes every champion
and seat artifact before and after the run and reports any change.

After the pipeline, the training desk feeds (snapshot, gate, models
manifest + pages) are regenerated into the state branch's feeds/ and
feeds/heartbeat.json is refreshed.

Mode discipline: "shadow" writes the autonomous-shadow branch (verification
only); "production" writes live-state and is the live writer after the
2026-12-05 cutover. The mode is resolved by the calling workflow.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import feeds  # noqa: E402

RETRAIN_TIMEOUT_S = 19800  # 5.5h — inside the 6h Actions job limit

GUARDED_FILES = [
    "models/stacker_champion.pkl",
    "models/stacker_champion.json",
    "models/ppo_champion.zip",
    "data/live_seat.json",
    "data/shadow_seat.json",
    "data/gated_seat.json",
    "data/ha_seat.json",
    "data/champ_seat.json",
]
GUARDED_DIRS = [
    "models/live_seat",
    "models/shadow_seat",
    "models/gated_seat",
    "models/ha_seat",
    "models/champ_seat",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def guarded_hashes(root: Path) -> dict[str, str]:
    """Hash every champion/seat artifact the retrain must never change."""
    out: dict[str, str] = {}
    for rel in GUARDED_FILES:
        path = root / rel
        if path.exists():
            out[rel] = _sha256(path)
    for rel_dir in GUARDED_DIRS:
        base = root / rel_dir
        if base.exists():
            for path in sorted(base.rglob("*")):
                if path.is_file():
                    out[str(path.relative_to(root))] = _sha256(path)
    return out


def _run_stats(root: Path) -> dict:
    db = root / "data" / "training.db"
    if not db.exists():
        return {"max_run_id": None, "new_runs": []}
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        max_id = con.execute("SELECT MAX(id) FROM runs").fetchone()[0]
    finally:
        con.close()
    return {"max_run_id": max_id, "new_runs": []}


def _runs_after(root: Path, run_id: int | None) -> list[dict]:
    db = root / "data" / "training.db"
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT id, kind, promoted FROM runs WHERE id > ? ORDER BY id",
            (run_id or 0,),
        ).fetchall()
    finally:
        con.close()
    return [{"id": r[0], "kind": r[1], "promoted": r[2]} for r in rows]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="project root (default: two levels above this script)",
    )
    parser.add_argument("--mode", required=True, choices=("shadow", "production"))
    parser.add_argument("--feeds-dir", type=Path, required=True)
    parser.add_argument("--skip-retrain", action="store_true")
    parser.add_argument("--skip-feeds", action="store_true")
    args = parser.parse_args(argv)

    if args.mode not in ("shadow", "production"):
        print(
            f"REFUSED: unknown mode {args.mode!r} (want shadow or production).",
            file=sys.stderr,
        )
        return 3
    if os.environ.get("TAM_PROMOTION_LOCK") == "0":
        print(
            "REFUSED: TAM_PROMOTION_LOCK=0 in the environment — the "
            "autonomous retrain never lifts the promotion lock.",
            file=sys.stderr,
        )
        return 3

    root = args.root.resolve()
    for rel in ("data/feed_tmp", "data/decisions", "data/cache", "models/archive"):
        (root / rel).mkdir(parents=True, exist_ok=True)

    before_hashes = guarded_hashes(root)
    before_stats = _run_stats(root)

    retrain: dict = {"ok": True, "returncode": 0, "skipped": args.skip_retrain}
    if not args.skip_retrain:
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "TAM_PROMOTION_LOCK": "1"}
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "src.training.nightly"],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                timeout=RETRAIN_TIMEOUT_S,
            )
            retrain = {
                "ok": proc.returncode == 0,
                "returncode": proc.returncode,
                "skipped": False,
                "stderr_tail": (proc.stderr or "").strip().splitlines()[-10:]
                if proc.returncode != 0
                else [],
            }
        except subprocess.TimeoutExpired:
            retrain = {
                "ok": False,
                "returncode": None,
                "skipped": False,
                "stderr_tail": [f"timed out after {RETRAIN_TIMEOUT_S}s"],
            }

    after_hashes = guarded_hashes(root)
    changed = sorted(
        rel
        for rel in set(before_hashes) | set(after_hashes)
        if before_hashes.get(rel) != after_hashes.get(rel)
    )
    new_runs = _runs_after(root, before_stats["max_run_id"])
    promoted_new = [r for r in new_runs if r["promoted"]]

    feed_results: dict[str, dict] = {}
    if not args.skip_feeds:
        feed_results = feeds.generate_feeds(root, args.feeds_dir, groups=("training",))
    heartbeat = feeds.write_heartbeat(root, args.feeds_dir, args.mode)

    lock_held = not changed and not promoted_new
    ok = (
        retrain["ok"]
        and lock_held
        and all(r["ok"] for r in feed_results.values())
    )
    summary = {
        "mode": args.mode,
        "ok": ok,
        "retrain": retrain,
        "guarded_artifacts_changed": changed,
        "new_runs": new_runs,
        "new_runs_promoted": promoted_new,
        "promotion_lock_held": lock_held,
        "feeds_ok": sum(1 for r in feed_results.values() if r["ok"]),
        "feeds_failed": [n for n, r in feed_results.items() if not r["ok"]],
        "heartbeat": heartbeat,
    }
    print(json.dumps(summary, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

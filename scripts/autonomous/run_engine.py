"""Autonomous trade engine runner (GitHub Actions).

Runs the five paper-book live steps sequentially in ONE process tree —
exactly the modules the local loops run, unmodified:

    src.trading.live         Book #1
    src.trading.live_shadow  Book #2
    src.trading.live_gated   Book #3
    src.trading.live_ha      Book #4
    src.trading.live_champ   Book #5

then regenerates every dashboard feed (all desks + master + training)
into the state branch's feeds/ directory and writes feeds/heartbeat.json.

State must already be synced into the work tree by state_sync.sh; this
script never touches git and never writes outside the project tree.

Mode discipline: "shadow" writes the autonomous-shadow branch (verification
only); "production" writes live-state and is the live writer after the
2026-12-05 cutover. The mode is resolved by the calling workflow.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import feeds  # noqa: E402

BOOK_MODULES = [
    ("book1", "src.trading.live"),
    ("book2", "src.trading.live_shadow"),
    ("book3", "src.trading.live_gated"),
    ("book4", "src.trading.live_ha"),
    ("book5", "src.trading.live_champ"),
]

BOOK_TIMEOUT_S = 2700  # generous: a post-freeze catch-up run chewed 155 candles


def _parse_processed(stdout: str) -> int | None:
    """Pull the {"processed": N, ...} summary a live step prints."""
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and "processed" in payload:
            return payload["processed"]
    return None


def run_books(root: Path) -> dict[str, dict]:
    results: dict[str, dict] = {}
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    for book, module in BOOK_MODULES:
        try:
            proc = subprocess.run(
                [sys.executable, "-m", module],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                timeout=BOOK_TIMEOUT_S,
            )
            results[book] = {
                "ok": proc.returncode == 0,
                "returncode": proc.returncode,
                "processed": _parse_processed(proc.stdout),
                "stderr_tail": (proc.stderr or "").strip().splitlines()[-5:]
                if proc.returncode != 0
                else [],
            }
        except subprocess.TimeoutExpired:
            results[book] = {
                "ok": False,
                "returncode": None,
                "processed": None,
                "stderr_tail": [f"timed out after {BOOK_TIMEOUT_S}s"],
            }
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="project root (default: two levels above this script)",
    )
    parser.add_argument("--mode", required=True, choices=("shadow", "production"))
    parser.add_argument(
        "--feeds-dir",
        type=Path,
        required=True,
        help="feeds/ directory on the state branch checkout",
    )
    parser.add_argument("--skip-books", action="store_true")
    parser.add_argument("--skip-feeds", action="store_true")
    args = parser.parse_args(argv)

    if args.mode not in ("shadow", "production"):
        print(
            f"REFUSED: unknown mode {args.mode!r} (want shadow or production).",
            file=sys.stderr,
        )
        return 3

    root = args.root.resolve()
    # Runtime scratch dirs the engine/feed builders expect to exist.
    for rel in ("data/feed_tmp", "data/decisions", "data/cache", "models/archive"):
        (root / rel).mkdir(parents=True, exist_ok=True)

    books: dict[str, dict] = {}
    processed: dict[str, int | None] = {}
    if not args.skip_books:
        books = run_books(root)
        processed = {book: r["processed"] for book, r in books.items()}
        # Book #6 (additive, isolated): own DB/seat/feeds; a failure is
        # recorded in the summary but never blocks books 1-5 or feeds.
        try:
            env = {**os.environ, "PYTHONUNBUFFERED": "1",
                   "PYTHONPATH": str(root / "src")}
            proc = subprocess.run(
                [sys.executable, "-m", "book6.live",
                 "--feeds-dir", str(args.feeds_dir)],
                cwd=root, env=env, capture_output=True, text=True,
                timeout=BOOK_TIMEOUT_S)
            books["book6"] = {
                "ok": proc.returncode == 0,
                "returncode": proc.returncode,
                "processed": _parse_processed(proc.stdout),
                "stderr_tail": (proc.stderr or "").strip().splitlines()[-5:]
                if proc.returncode != 0 else [],
            }
        except subprocess.TimeoutExpired:
            books["book6"] = {"ok": False, "returncode": None,
                              "processed": None,
                              "stderr_tail": ["timed out"]}
        processed["book6"] = books["book6"]["processed"]

    feed_results: dict[str, dict] = {}
    if not args.skip_feeds:
        feed_results = feeds.generate_feeds(root, args.feeds_dir)

    heartbeat = feeds.write_heartbeat(root, args.feeds_dir, args.mode, processed)

    ok = all(r["ok"] for n, r in books.items() if n != "book6") and all(
        r["ok"] for r in feed_results.values()
    )
    summary = {
        "mode": args.mode,
        "ok": ok,
        "books": books,
        "feeds_ok": sum(1 for r in feed_results.values() if r["ok"]),
        "feeds_failed": [n for n, r in feed_results.items() if not r["ok"]],
        "heartbeat": heartbeat,
    }
    print(json.dumps(summary, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

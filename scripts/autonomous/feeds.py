"""Feed generation + heartbeat for the autonomous (GitHub Actions) engine.

Regenerates every dashboard payload with the project's own compact.py
builders and writes them, verbatim, into a feeds/ directory that lives on
the state branch:

    feeds/book1/snapshot.json   (compact feed "trading")
    feeds/book1/ledger.json     (compact feed "ledger")
    ... one file per feed, grouped per desk ...
    feeds/master/master.json
    feeds/master/botday.json
    feeds/training/snapshot.json, gate.json, models_manifest.json,
    feeds/training/models_page_<i>.json, testclocks.json
    feeds/heartbeat.json

Dashboards fetch these files client-side (raw.githubusercontent serves
Access-Control-Allow-Origin: *), so no agent push is involved anywhere.

This module is stdlib-only; the compact builders run as subprocesses with
the same interpreter that runs the engine.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

# (compact CLI feed name, feeds/ group dir, output filename)
FEED_SPECS: list[tuple[str, str, str]] = [
    # Book #1 — Live desk
    ("trading", "book1", "snapshot.json"),
    ("ledger", "book1", "ledger.json"),
    ("market0", "book1", "market0.json"),
    ("market1", "book1", "market1.json"),
    ("vision", "book1", "vision.json"),
    ("fillctx", "book1", "fillctx.json"),
    # Book #2 — Shadow desk
    ("shadow", "book2", "snapshot.json"),
    ("shadow_ledger", "book2", "ledger.json"),
    ("shadow_market0", "book2", "market0.json"),
    ("shadow_market1", "book2", "market1.json"),
    ("shadow_vision0", "book2", "vision0.json"),
    ("shadow_vision1", "book2", "vision1.json"),
    ("shadow_race", "book2", "race.json"),
    ("shadow_veto", "book2", "veto.json"),
    # Book #3 — Gated desk
    ("gated", "book3", "snapshot.json"),
    ("gated_ledger", "book3", "ledger.json"),
    ("gated_market0", "book3", "market0.json"),
    ("gated_market1", "book3", "market1.json"),
    ("gated_vision0", "book3", "vision0.json"),
    ("gated_vision1", "book3", "vision1.json"),
    ("gated_race", "book3", "race.json"),
    ("gated_veto", "book3", "veto.json"),
    # Book #4 — HA desk
    ("ha", "book4", "snapshot.json"),
    ("ha_ledger", "book4", "ledger.json"),
    ("ha_market0", "book4", "market0.json"),
    ("ha_market1", "book4", "market1.json"),
    ("ha_vision0", "book4", "vision0.json"),
    ("ha_vision1", "book4", "vision1.json"),
    ("ha_race", "book4", "race.json"),
    # Book #5 — Champions desk
    ("champ", "book5", "snapshot.json"),
    ("champ_ledger", "book5", "ledger.json"),
    ("champ_market0", "book5", "market0.json"),
    ("champ_market1", "book5", "market1.json"),
    ("champ_vision0", "book5", "vision0.json"),
    ("champ_vision1", "book5", "vision1.json"),
    ("champ_indicators", "book5", "indicators.json"),
    ("champ_race", "book5", "race.json"),
    # Master desk
    ("master", "master", "master.json"),
    ("master_botday", "master", "botday.json"),
    # Training desk (models pages are generated dynamically, see below)
    ("training", "training", "snapshot.json"),
    ("gate", "training", "gate.json"),
    ("training_models", "training", "models_manifest.json"),
    ("training_testclocks", "training", "testclocks.json"),
    ("training_evidence", "training", "evidence.json"),
]

FEED_GROUPS = ("book1", "book2", "book3", "book4", "book5", "master", "training")

BOOK_STATE = {
    "book1": ("paper.db", "live_state.json"),
    "book2": ("paper_shadow.db", "live_state_shadow.json"),
    "book3": ("paper_gated.db", "live_state_gated.json"),
    "book4": ("paper_ha.db", "live_state_ha.json"),
    "book5": ("paper_champ.db", "live_state_champ.json"),
}

FEED_TIMEOUT_S = 900


def _extract_json(stdout: str) -> dict:
    """Parse the JSON payload from a compact CLI run.

    Some feeds print a `market_data: SOURCE=...` log line before the JSON;
    the payload is the JSON object starting at the first '{'.
    """
    start = stdout.find("{")
    if start < 0:
        raise ValueError("no JSON object in compact output")
    return json.loads(stdout[start:])


def _run_compact(root: Path, feed: str, extra_args: tuple[str, ...] = ()) -> dict:
    proc = subprocess.run(
        [sys.executable, "-m", "src.dashboards.compact", feed, *extra_args],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=FEED_TIMEOUT_S,
    )
    if proc.returncode != 0:
        tail = (proc.stderr or "").strip().splitlines()[-5:]
        raise RuntimeError(f"compact {feed} exited {proc.returncode}: {tail}")
    return _extract_json(proc.stdout)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":")) + "\n")
    tmp.replace(path)


def generate_feeds(
    root: Path,
    feeds_dir: Path,
    groups: tuple[str, ...] | None = None,
) -> dict[str, dict]:
    """Generate the compact feeds for the given groups (default: all).

    Returns {feed_name: {"ok": bool, "path": str, "error": str|None}}.
    A failing feed never aborts the others; callers decide the exit code.
    """
    wanted = set(groups) if groups else set(FEED_GROUPS)
    results: dict[str, dict] = {}
    for feed, group, filename in FEED_SPECS:
        if group not in wanted:
            continue
        out_path = feeds_dir / group / filename
        try:
            payload = _run_compact(root, feed)
            _write_json(out_path, payload)
            results[feed] = {"ok": True, "path": str(out_path), "error": None}
        except Exception as exc:  # keep generating the remaining feeds
            results[feed] = {"ok": False, "path": str(out_path), "error": str(exc)}

    if "training" in wanted:
        # Paginated models index: the manifest says how many pages exist.
        manifest = results.get("training_models", {})
        if manifest.get("ok"):
            try:
                manifest_payload = json.loads(
                    (feeds_dir / "training" / "models_manifest.json").read_text()
                )
                pages = int(manifest_payload["pages"])
            except Exception as exc:
                results["training_models_pages"] = {
                    "ok": False,
                    "path": str(feeds_dir / "training"),
                    "error": f"manifest unreadable: {exc}",
                }
                pages = 0
            # Drop stale pages from earlier runs before writing fresh ones.
            for stale in (feeds_dir / "training").glob("models_page_*.json"):
                stale.unlink()
            page_errors = []
            for i in range(pages):
                name = f"training_models_page_{i}"
                out_path = feeds_dir / "training" / f"models_page_{i}.json"
                try:
                    payload = _run_compact(root, "training_models_page", (str(i),))
                    _write_json(out_path, payload)
                except Exception as exc:
                    page_errors.append(f"page {i}: {exc}")
            results["training_models_pages"] = {
                "ok": not page_errors,
                "path": str(feeds_dir / "training"),
                "error": "; ".join(page_errors) or None,
                "pages": pages,
            }
    return results


def _last_equity_row(db_path: Path) -> dict | None:
    if not db_path.exists():
        return None
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        row = con.execute(
            "SELECT ts, equity, cash, btc FROM equity ORDER BY ts DESC LIMIT 1"
        ).fetchone()
    finally:
        con.close()
    if row is None:
        return None
    return {"ts": row[0], "equity": row[1], "cash": row[2], "btc": row[3]}


def build_heartbeat(
    root: Path,
    mode: str,
    processed: dict[str, int | None] | None = None,
) -> dict:
    """Assemble feeds/heartbeat.json from live state + DB tails."""
    processed = processed or {}
    books: dict[str, dict] = {}
    for book, (db_name, state_name) in BOOK_STATE.items():
        entry: dict = {"processed": processed.get(book)}
        state_path = root / "data" / state_name
        if state_path.exists():
            state = json.loads(state_path.read_text())
            entry["last_candle"] = state.get("last_ts")
            entry["stance"] = state.get("last_stance")
            entry["p_up"] = state.get("last_p_up")
        last = _last_equity_row(root / "data" / db_name)
        if last is not None:
            entry.update(
                {
                    "equity_ts": last["ts"],
                    "equity": last["equity"],
                    "cash": last["cash"],
                    "btc": last["btc"],
                }
            )
        books[book] = entry

    # Book #6 (additive): own state mirror, different field names. It was
    # absent from the heartbeat, so its 2026-12-29 freeze (~20h) was
    # invisible here. Surface it like the other books.
    b6_path = root / "data" / "book6_state.json"
    if b6_path.exists():
        b6 = json.loads(b6_path.read_text())
        books["book6"] = {
            "processed": processed.get("book6"),
            "last_candle": b6.get("last_processed"),
            "stance": None,
            "p_up": None,
            "equity_ts": b6.get("last_processed"),
            "equity": b6.get("equity"),
            "cash": b6.get("cash"),
            "btc": b6.get("btc"),
            "bar_revisions": b6.get("bar_revisions"),
        }

    training: dict = {}
    training_db = root / "data" / "training.db"
    if training_db.exists():
        con = sqlite3.connect(f"file:{training_db}?mode=ro", uri=True)
        try:
            max_id, count, max_ts = con.execute(
                "SELECT MAX(id), COUNT(*), MAX(ts) FROM runs"
            ).fetchone()
        finally:
            con.close()
        training = {
            "max_run_id": max_id,
            "run_count": count,
            "last_run_ts": max_ts,
        }

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mode": mode,
        "books": books,
        "training": training,
    }


def write_heartbeat(
    root: Path,
    feeds_dir: Path,
    mode: str,
    processed: dict[str, int | None] | None = None,
) -> dict:
    heartbeat = build_heartbeat(root, mode, processed)
    _write_json(feeds_dir / "heartbeat.json", heartbeat)
    return heartbeat

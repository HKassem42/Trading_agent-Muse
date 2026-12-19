"""Tests for the autonomous (GitHub Actions) runner package.

Hermetic: no engine runs, no network. Covers the packaging contract —
feed coverage vs compact.py's builders, the mode guard (production
accepted post-cutover, unknown modes refused), the promotion-lock
refusal, heartbeat assembly, the state whitelist, and state_sync.sh
round-trip behaviour (incl. train_tmp junk exclusion).
"""

from __future__ import annotations

import importlib.util
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
AUTO = ROOT / "scripts" / "autonomous"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, AUTO / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(AUTO))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(AUTO))
    return module


feeds = _load("feeds")
run_engine = _load("run_engine")
run_retrain = _load("run_retrain")

# The 44 feeds dispatched through compact.py's `builders` dict (the 45th
# CLI name, training_models_page, is generated dynamically from the
# manifest and covered separately).
EXPECTED_COMPACT_FEEDS = {
    "trading", "ledger", "market0", "market1", "vision", "fillctx",
    "shadow", "shadow_ledger", "shadow_market0", "shadow_market1",
    "shadow_vision0", "shadow_vision1", "shadow_race", "shadow_veto",
    "gated", "gated_ledger", "gated_market0", "gated_market1",
    "gated_vision0", "gated_vision1", "gated_race", "gated_veto",
    "ha", "ha_ledger", "ha_market0", "ha_market1",
    "ha_vision0", "ha_vision1", "ha_race",
    "champ", "champ_ledger", "champ_market0", "champ_market1",
    "champ_vision0", "champ_vision1", "champ_indicators", "champ_race",
    "master", "master_botday", "training", "gate", "training_models",
    "training_testclocks", "training_evidence",
}


def test_feed_specs_cover_every_compact_feed_exactly_once():
    names = [spec[0] for spec in feeds.FEED_SPECS]
    assert set(names) == EXPECTED_COMPACT_FEEDS
    assert len(names) == len(set(names)), "duplicate feed in FEED_SPECS"
    # Output paths are unique per desk group.
    paths = [(g, f) for _, g, f in feeds.FEED_SPECS]
    assert len(paths) == len(set(paths))


def test_engine_refuses_unknown_mode(tmp_path):
    # Production is accepted since the cutover; anything that is not
    # shadow/production is refused before anything runs (argparse
    # choices, with the in-main guard as defense in depth).
    with pytest.raises(SystemExit) as excinfo:
        run_engine.main(
            ["--mode", "bogus", "--feeds-dir", str(tmp_path / "feeds")]
        )
    assert excinfo.value.code == 2
    assert not (tmp_path / "feeds").exists()


def test_retrain_refuses_unknown_mode(tmp_path):
    with pytest.raises(SystemExit) as excinfo:
        run_retrain.main(
            ["--mode", "bogus", "--feeds-dir", str(tmp_path / "feeds")]
        )
    assert excinfo.value.code == 2


def test_retrain_refuses_unlocked_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("TAM_PROMOTION_LOCK", "0")
    rc = run_retrain.main(
        ["--mode", "shadow", "--feeds-dir", str(tmp_path / "feeds")]
    )
    assert rc == 3


def _make_book_db(path: Path, equity: float) -> None:
    con = sqlite3.connect(path)
    con.execute(
        "CREATE TABLE equity (ts TEXT, equity REAL, cash REAL, btc REAL, price REAL)"
    )
    con.execute(
        "INSERT INTO equity VALUES ('2026-01-01T00:00:00', ?, ?, 0.0, 50000.0)",
        (equity, equity),
    )
    con.commit()
    con.close()


def test_heartbeat_reads_state_and_db_tails(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    for book, (db_name, state_name) in feeds.BOOK_STATE.items():
        _make_book_db(data / db_name, 100_000.0)
        (data / state_name).write_text(
            json.dumps(
                {
                    "last_ts": "2026-01-01T00:00:00",
                    "last_stance": "hold",
                    "last_p_up": 0.5,
                }
            )
        )
    con = sqlite3.connect(data / "training.db")
    con.execute(
        "CREATE TABLE runs (id INTEGER PRIMARY KEY, ts TEXT, kind TEXT,"
        " metrics TEXT, promoted INTEGER)"
    )
    con.execute(
        "INSERT INTO runs VALUES (7, '2026-01-01T00:00:00', 'stacker', '{}', 0)"
    )
    con.commit()
    con.close()

    hb = feeds.build_heartbeat(tmp_path, "shadow", {"book1": 2})
    assert hb["mode"] == "shadow"
    assert hb["books"]["book1"]["processed"] == 2
    assert hb["books"]["book1"]["equity"] == 100_000.0
    assert hb["books"]["book5"]["last_candle"] == "2026-01-01T00:00:00"
    assert hb["training"]["max_run_id"] == 7
    assert hb["training"]["run_count"] == 1


def _read_list(path: Path) -> list[str]:
    return [
        line.strip()
        for line in path.read_text().splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def test_whitelist_paths_exist_in_repo():
    # The junk pattern must never be whitelisted.
    for rel in _read_list(AUTO / "whitelist.txt"):
        assert "train_tmp" not in rel
    if not (ROOT / "data" / "paper.db").exists():
        pytest.skip("code-only checkout: state files not present")
    for rel in _read_list(AUTO / "whitelist.txt"):
        assert (ROOT / rel).exists(), f"whitelisted path missing: {rel}"


def test_state_sync_roundtrip_and_junk_exclusion(tmp_path):
    work = tmp_path / "work"
    state = tmp_path / "state"
    (work / "data").mkdir(parents=True)
    (work / "models" / "seat").mkdir(parents=True)
    (work / "data" / "book.db").write_bytes(b"db-bytes")
    (work / "data" / "train_tmp_999.db").write_bytes(b"junk")
    (work / "models" / "seat" / "m.pkl").write_bytes(b"model")

    whitelist = tmp_path / "wl.txt"
    whitelist.write_text("data/book.db\nmodels/seat/\n")
    env = {
        **os.environ,
        "TAM_STATE_WHITELIST": str(whitelist),
        "TAM_STATE_OPTIONAL": str(tmp_path / "absent.txt"),
    }
    script = str(AUTO / "state_sync.sh")

    out = subprocess.run(
        ["bash", script, "out", str(work), str(state)],
        capture_output=True, text=True, env=env,
    )
    assert out.returncode == 0, out.stderr
    assert (state / "data" / "book.db").read_bytes() == b"db-bytes"
    assert (state / "models" / "seat" / "m.pkl").read_bytes() == b"model"
    assert not (state / "data" / "train_tmp_999.db").exists()

    work2 = tmp_path / "work2"
    back = subprocess.run(
        ["bash", script, "in", str(work2), str(state)],
        capture_output=True, text=True, env=env,
    )
    assert back.returncode == 0, back.stderr
    assert (work2 / "data" / "book.db").read_bytes() == b"db-bytes"
    assert (work2 / "models" / "seat" / "m.pkl").read_bytes() == b"model"


def test_state_sync_in_fails_loudly_on_missing_required(tmp_path):
    whitelist = tmp_path / "wl.txt"
    whitelist.write_text("data/definitely_missing.db\n")
    env = {
        **os.environ,
        "TAM_STATE_WHITELIST": str(whitelist),
        "TAM_STATE_OPTIONAL": str(tmp_path / "absent.txt"),
    }
    proc = subprocess.run(
        ["bash", str(AUTO / "state_sync.sh"), "in",
         str(tmp_path / "w"), str(tmp_path / "s")],
        capture_output=True, text=True, env=env,
    )
    assert proc.returncode == 1
    assert "REQUIRED path missing" in proc.stderr

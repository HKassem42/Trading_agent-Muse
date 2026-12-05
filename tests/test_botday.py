"""Bot's Day clock feed (Master desk): per-hour-of-day decision counts.

The feed is a pure aggregation of stored records — data/decisions/
book{1..5}.jsonl (one row per decision, UTC ts) plus the Book #3 gate
record (data/paper_gated.db gate_decisions, the authoritative gate
record). Nothing is invented: every count is an exact record count,
and the builder cross-foots its own output (hour sums = total, books
sum = total, vetoed + taken = attempts, per-hour action sums = n).

The old pipeline (hidden_files/botday_feed.py + push_botday) produced
this same shape for the Master desk; the autonomous engine now
generates it as feeds/master/botday.json and the desk fetches it
client-side. Unknown actions/verdicts and missing inputs fail loudly
— a wrong clock is worse than no clock.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from src.dashboards.botday import build_botday


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _write_gate_db(path: Path, rows: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE gate_decisions (ts TEXT, verdict TEXT)")
    con.executemany("INSERT INTO gate_decisions VALUES (?, ?)", rows)
    con.commit()
    con.close()


def _fixture_root(tmp_path: Path) -> Path:
    # Hand-computed fixture: all Detroit times are EDT (UTC-4) here.
    _write_jsonl(tmp_path / "data" / "decisions" / "book1.jsonl", [
        {"ts": "2026-06-15T04:30:00", "action": "BUY"},    # 00:30 Detroit -> h0
        {"ts": "2026-06-15T15:00:00", "action": "HOLD"},   # 11:00 Detroit -> h11
        {"ts": "2026-06-16T02:00:00", "action": "SELL"},   # 22:00 Detroit (Jun 15) -> h22
    ])
    _write_jsonl(tmp_path / "data" / "decisions" / "book2.jsonl", [
        {"ts": "2026-06-15T16:00:00", "action": "SHORT"},  # 12:00 Detroit -> h12
    ])
    for b in (3, 4, 5):
        _write_jsonl(tmp_path / "data" / "decisions" / f"book{b}.jsonl", [])
    _write_gate_db(tmp_path / "data" / "paper_gated.db", [
        ("2026-06-15T15:30:00", "VETOED"),  # h11
        ("2026-06-15T16:30:00", "TAKEN"),   # h12
    ])
    return tmp_path


def test_exact_aggregation(tmp_path):
    out = build_botday(_fixture_root(tmp_path))
    assert out["tz"] == "America/Detroit"
    assert out["from"] == "2026-06-15"
    assert out["to"] == "2026-06-15"
    assert out["total"] == 4
    assert out["books"] == {"1": 3, "2": 1, "3": 0, "4": 0, "5": 0}
    assert out["gate"] == {"attempts": 2, "taken": 1, "vetoed": 1}
    assert len(out["hours"]) == 24
    assert [h["h"] for h in out["hours"]] == list(range(24))
    by_h = {h["h"]: h for h in out["hours"]}
    assert by_h[0] == {"h": 0, "n": 1, "buy": 1, "sell": 0, "short": 0,
                       "cover": 0, "hold": 0, "veto": 0, "taken": 0}
    assert by_h[11] == {"h": 11, "n": 1, "buy": 0, "sell": 0, "short": 0,
                        "cover": 0, "hold": 1, "veto": 1, "taken": 0}
    assert by_h[12] == {"h": 12, "n": 1, "buy": 0, "sell": 0, "short": 1,
                        "cover": 0, "hold": 0, "veto": 0, "taken": 1}
    assert by_h[22] == {"h": 22, "n": 1, "buy": 0, "sell": 1, "short": 0,
                        "cover": 0, "hold": 0, "veto": 0, "taken": 0}
    for h in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13, 14, 15, 16, 17, 18, 19,
              20, 21, 23):
        assert by_h[h]["n"] == 0
        assert by_h[h]["buy"] == by_h[h]["sell"] == by_h[h]["short"] == 0
        assert by_h[h]["cover"] == by_h[h]["hold"] == 0
        assert by_h[h]["veto"] == by_h[h]["taken"] == 0
    # Cross-foot: the builder's own self-checks must hold on the output.
    assert sum(h["n"] for h in out["hours"]) == out["total"]
    assert sum(out["books"].values()) == out["total"]
    assert out["gate"]["vetoed"] + out["gate"]["taken"] == out["gate"]["attempts"]
    assert all(h["buy"] + h["sell"] + h["short"] + h["cover"] + h["hold"] == h["n"]
               for h in out["hours"])


def test_dst_spring_forward_has_no_2am(tmp_path):
    # 2026-03-08: clocks jump 02:00 -> 03:00 in Detroit. 06:30Z is 01:30
    # EST (h1); 07:30Z is 03:30 EDT (h3); hour 2 must stay empty.
    _write_jsonl(tmp_path / "data" / "decisions" / "book1.jsonl", [
        {"ts": "2026-03-08T06:30:00", "action": "BUY"},
        {"ts": "2026-03-08T07:30:00", "action": "SELL"},
    ])
    for b in (2, 3, 4, 5):
        _write_jsonl(tmp_path / "data" / "decisions" / f"book{b}.jsonl", [])
    _write_gate_db(tmp_path / "data" / "paper_gated.db", [])
    out = build_botday(tmp_path)
    by_h = {h["h"]: h for h in out["hours"]}
    assert by_h[1]["buy"] == 1 and by_h[1]["n"] == 1
    assert by_h[2]["n"] == 0
    assert by_h[3]["sell"] == 1 and by_h[3]["n"] == 1
    assert out["total"] == 2


def test_unknown_action_fails_loudly(tmp_path):
    _write_jsonl(tmp_path / "data" / "decisions" / "book1.jsonl", [
        {"ts": "2026-06-15T04:30:00", "action": "MOON"},
    ])
    for b in (2, 3, 4, 5):
        _write_jsonl(tmp_path / "data" / "decisions" / f"book{b}.jsonl", [])
    _write_gate_db(tmp_path / "data" / "paper_gated.db", [])
    with pytest.raises(ValueError, match="unknown action"):
        build_botday(tmp_path)


def test_unknown_verdict_fails_loudly(tmp_path):
    _write_jsonl(tmp_path / "data" / "decisions" / "book1.jsonl", [])
    for b in (2, 3, 4, 5):
        _write_jsonl(tmp_path / "data" / "decisions" / f"book{b}.jsonl", [])
    _write_gate_db(tmp_path / "data" / "paper_gated.db", [
        ("2026-06-15T15:30:00", "MAYBE"),
    ])
    with pytest.raises(ValueError, match="unknown gate verdict"):
        build_botday(tmp_path)


def test_missing_decision_file_fails_loudly(tmp_path):
    # No data/decisions at all: fail, never emit an empty clock.
    _write_gate_db(tmp_path / "data" / "paper_gated.db", [])
    with pytest.raises(FileNotFoundError):
        build_botday(tmp_path)

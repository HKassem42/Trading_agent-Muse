"""Bot's Day clock feed generator (display only).

Reads the live decision logs data/decisions/book{1..5}.jsonl (UTC hourly
candles, one row per decision) plus the Book #3 gate record
data/paper_gated.db gate_decisions, and aggregates them by hour of day in
America/Detroit. Published as feeds/master/botday.json by the autonomous
engine; the Master desk fetches it client-side (this replaces the old
push_botday channel, whose generator lived in
goals/.../hidden_files/botday_feed.py).

Output shape (JSON, all counts are exact record counts, nothing invented):
{
  "tz": "America/Detroit",
  "from": "2026-10-31", "to": "2026-12-05",   # Detroit dates covered
  "total": 2070,                                # decisions across all books
  "books": {"1": 496, "2": 496, "3": 496, "4": 379, "5": 203},
  "gate": {"attempts": 70, "taken": 22, "vetoed": 48},
  "hours": [                                     # h = Detroit hour 0..23
    {"h": 0, "n": 86, "buy": 3, "sell": 40, "short": 2, "cover": 1,
     "hold": 40, "veto": 2, "taken": 1},
    ... 24 entries ...
  ]
}
Hour h covers Detroit wall-clock [h:00, h+1:00). A decision row's UTC ts is
converted to Detroit time with zoneinfo (DST handled by the tz database).
Veto/taken counts come from the gate_decisions table (the authoritative gate
record), NOT from the book3 jsonl gate_verdict field, because the jsonl
starts 2026-10-31T22:00Z while the gate record starts 2026-10-30T20:00Z.

Failures are loud: an unknown action/verdict or a missing input raises
instead of emitting a wrong or empty clock. Stdlib only.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

DETROIT = ZoneInfo("America/Detroit")
ACTIONS = ("buy", "sell", "short", "cover", "hold")


def detroit_hour(ts: str) -> int:
    dt = datetime.fromisoformat(ts)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(DETROIT).hour


def detroit_date(ts: str) -> str:
    dt = datetime.fromisoformat(ts)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(DETROIT).date().isoformat()


def build_botday(root: Path) -> dict:
    """Aggregate the Bot's Day clock from the decision logs + gate record."""
    root = Path(root)
    hours = [Counter() for _ in range(24)]
    books: dict[str, int] = {}
    total = 0
    dmin, dmax = None, None
    for b in range(1, 6):
        n = 0
        path = root / "data" / "decisions" / f"book{b}.jsonl"
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                h = detroit_hour(d["ts"])
                dd = detroit_date(d["ts"])
                dmin = dd if dmin is None or dd < dmin else dmin
                dmax = dd if dmax is None or dd > dmax else dmax
                act = str(d["action"]).lower()
                if act not in ACTIONS:
                    raise ValueError(f"unknown action {act!r}")
                hours[h]["n"] += 1
                hours[h][act] += 1
                n += 1
        books[str(b)] = n
        total += n

    # Gate record: authoritative veto/taken counts by Detroit hour.
    gate = Counter()
    con = sqlite3.connect(root / "data" / "paper_gated.db")
    try:
        for ts, verdict in con.execute("select ts, verdict from gate_decisions"):
            h = detroit_hour(ts)
            gate["attempts"] += 1
            if verdict == "VETOED":
                gate["vetoed"] += 1
                hours[h]["veto"] += 1
            elif verdict == "TAKEN":
                gate["taken"] += 1
                hours[h]["taken"] += 1
            else:
                raise ValueError(f"unknown gate verdict {verdict!r}")
    finally:
        con.close()

    out = {
        "tz": "America/Detroit",
        "from": dmin,
        "to": dmax,
        "total": total,
        "books": books,
        "gate": {
            "attempts": gate["attempts"],
            "taken": gate["taken"],
            "vetoed": gate["vetoed"],
        },
        "hours": [
            {
                "h": h,
                "n": c["n"],
                "buy": c["buy"],
                "sell": c["sell"],
                "short": c["short"],
                "cover": c["cover"],
                "hold": c["hold"],
                "veto": c["veto"],
                "taken": c["taken"],
            }
            for h, c in enumerate(hours)
        ],
    }
    # Self-checks: nothing lost in aggregation.
    if sum(x["n"] for x in out["hours"]) != total:
        raise ValueError("hour sums != total")
    if sum(books.values()) != total:
        raise ValueError("book sums != total")
    if gate["vetoed"] + gate["taken"] != gate["attempts"]:
        raise ValueError("vetoed + taken != attempts")
    if not all(
        x["buy"] + x["sell"] + x["short"] + x["cover"] + x["hold"] == x["n"]
        for x in out["hours"]
    ):
        raise ValueError("per-hour action sums != n")
    return out


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    root = Path(__file__).resolve().parents[2]
    out = build_botday(root)
    dest = Path(argv[0]) if argv else Path("botday.json")
    dest.write_text(json.dumps(out))
    print(
        f"wrote {dest} total={out['total']} gate={out['gate']} "
        f"bytes={dest.stat().st_size}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

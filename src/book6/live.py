"""Book #6 hourly live step (GitHub Actions, sole writer).

Additive only: reads/writes Book #6's own DB/state/feeds; the five
existing books are never touched (race feed reads Book #5 equity
read-only, as before). Seeds flat $100k at the anchor pinned in
seat.json on first run; thereafter idempotent hourly steps. Prints a
{"processed": N, ...} summary line like the other books.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from book6 import data as bd
from book6 import feeds as bfeeds
from book6.engine import Book6Engine, ROOT

WARMUP_DAYS = 400


def _fetch_recent(days: int):
    end = pd.Timestamp.now(tz="UTC").tz_localize(None).floor("h")
    bars = bd.fetch_coinbase_history(end - pd.Timedelta(days=days), end)
    bars = bars[bars.index < end]          # closed bars only
    try:
        dvol = bd.fetch_dvol(end - pd.Timedelta(days=days), end)
    except Exception:
        dvol = None                        # gated: NA, never faked
    return bars, dvol


def run(feeds_dir: Path, fetch=_fetch_recent) -> dict:
    eng = Book6Engine()
    anchor = pd.Timestamp(eng.seat["anchor"])
    seeded = eng._meta_get("anchor") is not None
    bars, dvol = fetch(WARMUP_DAYS if not seeded else 30)
    if dvol is not None and len(dvol):
        eng.dvol = dvol
    if not seeded:
        warm = bars[(bars.index < anchor)
                    & (bars.index >= anchor - pd.Timedelta(days=WARMUP_DAYS))]
        if len(warm) < 24 * 200:
            raise RuntimeError(
                f"warmup too short ({len(warm)} bars); refusing to seed")
        eng.seed(warm, anchor)
    before = eng.status().get("last_processed")
    summary = eng.step_many(bars[bars.index >= anchor])
    paths = bfeeds.write_feeds(eng, Path(feeds_dir) / "book6")
    processed = 0
    if summary["last_processed"] and before != summary["last_processed"]:
        processed = 1
    out = {"processed": processed, "book": 6, "mode": summary["mode"],
           "variant": summary["variant"], "anchor": summary["anchor"],
           "last_processed": summary["last_processed"],
           "equity": summary["equity"], "n_fills": summary["n_fills"],
           "feeds": [str(p) for p in paths]}
    print(json.dumps(out))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="book6.live")
    ap.add_argument("--feeds-dir", type=Path, required=True,
                    help="state-branch feeds/ dir; book6/ written inside")
    args = ap.parse_args(argv)
    run(args.feeds_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

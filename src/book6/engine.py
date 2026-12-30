"""Book #6 engine (stage 5): isolated, shadow/paper, build-ready.

G1 FAILED at stage 4 (A+meta DSR ~0.74 < 0.95, shuffled-label null
p = 0.267, pooled OOS AUC 0.467 — stage4-meta.md). Book #6 therefore
does NOT trade until Kass rules on the abandon-rule discussion. The
default mode is "shadow": the 6h decision clock and hourly stop
management run, every decision is recorded, NO fills are taken, and
equity stays at the $100,000 flat seed. Flipping the seat to "paper"
is Kass's call alone; the same step path then fills through the seat
gate. There is no live-money path in this module at all, and no
GitHub Actions integration yet (that is the approval-gated next step).

Isolation: own DB (data/paper_book6.db), own state mirror
(data/book6_state.json), own seat (models/book6_seat/seat.json). The
five existing books are never read or written here (the race feed
reads Book #5's equity read-only; the engine does not).

Design choices, stated plainly:
- Event-sourced replay. Bars are the source of truth (PK = bar start,
  UTC). Each step appends new closed 1h bars, then replays the whole
  live window through book6.backtester — the exact exit policy that
  was graded in stages 3/4 — so hourly stops, ratchets, pyramid,
  cooldown and breaker can never drift from the tested semantics.
  Replay over a few thousand hourly bars is milliseconds.
- Idempotent: re-stepping identical bars is a no-op; a conflicting
  bar for an existing timestamp raises BarConflict (loud, never a
  silent overwrite).
- Hash-pinned seat: seat.json carries sha256 of its canonical config.
  Any edit without re-pinning raises SeatHashMismatch, and stepping
  with a different seat than the DB was seeded with also raises —
  history is never quietly rewritten under a new variant. Re-seating
  is an explicit procedure (models/book6_seat/README.md).
- Seat variant is parameterizable ("A+meta" default as designed,
  "A+meta-longonly", "A", "A-longonly"). Long-only is NOT the default:
  picking it after seeing stage-4 numbers would be selection.
- No meta model was persisted at stage 4 (worker died before the
  results write), so the default seat has model_file=None: q is
  blank (never faked) and A+meta paper entries block with reason
  "no_seat_model". A scorer can be injected (tests) or seated later
  as a hash-pinned pickle with predict_q(row_dict) -> float.
- Crown-following seat policy is recorded in the seat: the seat
  re-pins only on a recorded crowning ruling + Kass approval, never
  auto-follows a nightly challenger; while G1 stands failed, no
  seating change happens without Kass's ruling.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from book6 import backtester as bt
from book6 import features as bf
from book6 import rule as br
from book6.config import (DECISION_HOURS_UTC, FEATURES_CORE,
                          FEATURES_GATED, MAX_TRIALS, Book6Config)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = ROOT / "data" / "paper_book6.db"
DEFAULT_STATE = ROOT / "data" / "book6_state.json"
DEFAULT_SEAT = ROOT / "models" / "book6_seat" / "seat.json"

VARIANTS = ("A+meta", "A+meta-longonly", "A", "A-longonly",
            "ungated-base-longonly")
MODES = ("shadow", "paper")

# Stage-4 G1 record (stage4-meta.md, 2026-12-18). DSR exact value was
# never recorded; ~0.74 is the bounded estimate at stage-3 dispersion.
G1_RECORD = {
    "verdict": "FAILED",
    "primary": "A+meta",
    "median_path_expectancy_r": 0.247,
    "paths_positive": "9/11",
    "pbo": 0.111,
    "dsr_approx": 0.74,
    "dsr_gate": 0.95,
    "dsr_exact_recorded": False,
    "null_p": 0.267,
    "auc": 0.467,
    "note": "DSR leg failed; gate selection indistinguishable from "
            "shuffled labels. Awaiting Kass ruling — no trading.",
    "source": "stage4-meta.md (2026-12-18)",
}


class SeatHashMismatch(RuntimeError):
    pass


class BarConflict(RuntimeError):
    pass


def seat_hash(seat: dict) -> str:
    body = {k: v for k, v in seat.items() if k != "seat_hash"}
    canonical = json.dumps(body, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()


def default_seat() -> dict:
    seat = {
        "book": 6,
        "name": "Book #6 — 6h trend + meta gate (shadow)",
        "color": "#14b8a6",
        "variant": "A+meta",
        "mode": "shadow",
        "initial_equity": 100_000.0,
        "decision_hours_utc": list(DECISION_HOURS_UTC),
        "rule": {"donchian_hi": 0.80, "er72_min": 0.30},
        "meta": {
            "model_file": None,
            "model_sha256": None,
            "threshold": None,
            "coverage": 0.12,
            "margin": 0.04,
            "note": "No trained gate persisted at stage 4; q stays "
                    "blank and A+meta entries block until a gate is "
                    "seated + hash-pinned with Kass approval.",
        },
        "config": {"fee": 0.0015, "risk_per_r": 0.005,
                   "r_floor": 0.02, "max_exposure": 0.75},
        "g1": dict(G1_RECORD),
        "seat_policy": {
            "policy": "crown_follower",
            "rule": "Seat re-pins only on a recorded crowning ruling "
                    "plus Kass approval; never auto-follows a nightly "
                    "challenger. G1 failed 2026-12-18, so no seating "
                    "or mode change until Kass rules. Book #5 stays "
                    "locked on Era 3 (driver 153 + eyes 152), "
                    "untouched by this book.",
            "provisional_crown_rule": "45 forward days beating the "
                                      "random-entry placebo (design "
                                      "v2.1), only if Kass seats it.",
        },
        "trial_ledger_max": MAX_TRIALS,
        "placebo": {"seed": 6, "candidate_rate": 758 / 12364,
                    "long_share": 460 / 758},
    }
    seat["seat_hash"] = seat_hash(seat)
    return seat


def load_seat(path) -> dict:
    seat = json.loads(Path(path).read_text())
    if seat.get("variant") not in VARIANTS:
        raise SeatHashMismatch(f"unknown variant {seat.get('variant')!r}")
    if seat.get("mode") not in MODES:
        raise SeatHashMismatch(f"unknown mode {seat.get('mode')!r}")
    if seat.get("seat_hash") != seat_hash(seat):
        raise SeatHashMismatch(
            "seat.json hash mismatch — config was edited without "
            "re-pinning; refusing to step (loud failure by design)")
    return seat


_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS bars(
  ts TEXT PRIMARY KEY, open REAL, high REAL, low REAL, close REAL,
  volume REAL, is_gap INTEGER, is_warmup INTEGER);
CREATE TABLE IF NOT EXISTS decisions(
  decision_ts TEXT PRIMARY KEY, side INTEGER, q REAL, threshold REAL,
  verdict TEXT, reason TEXT, features_json TEXT);
CREATE TABLE IF NOT EXISTS fills(
  ts TEXT, kind TEXT, qty_signed REAL, price REAL, fee REAL,
  UNIQUE(ts, kind, qty_signed, price));
CREATE TABLE IF NOT EXISTS trades(
  decision_ts TEXT, entry_ts TEXT, exit_ts TEXT, side INTEGER,
  entry_price REAL, exit_price REAL, qty REAL, tranches INTEGER,
  r_multiple REAL, net_pnl REAL, fees REAL, exit_reason TEXT);
CREATE TABLE IF NOT EXISTS equity(
  ts TEXT PRIMARY KEY, equity REAL, cash REAL, btc REAL, price REAL);
"""


def _iso(t) -> str:
    return pd.Timestamp(t).strftime("%Y-%m-%dT%H:%M:%S")


class Book6Engine:
    def __init__(self, db_path=DEFAULT_DB, state_path=DEFAULT_STATE,
                 seat_path=DEFAULT_SEAT, scorer=None, dvol=None):
        self.db_path, self.state_path = Path(db_path), Path(state_path)
        self.seat_path = Path(seat_path)
        self.scorer = scorer          # injected q scorer (tests/seating)
        self.dvol = dvol              # gated DVOL frame or None (NA)
        self.seat = load_seat(self.seat_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(self.db_path)
        self.con.executescript(_SCHEMA)
        self.con.commit()

    # ------------------------------------------------------------ meta
    def _meta_get(self, key):
        row = self.con.execute(
            "SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def _meta_set(self, key, value):
        self.con.execute(
            "INSERT INTO meta(key,value) VALUES(?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, str(value)))

    # ------------------------------------------------------------ seed
    def seed(self, warmup_bars: pd.DataFrame, anchor) -> dict:
        """Seed flat $100k at `anchor` (a 6h boundary) with warmup bars
        strictly before it. Re-seeding a seeded DB is a loud error."""
        if self._meta_get("anchor"):
            raise RuntimeError("book6 DB already seeded; refusing to "
                               "re-seed over history")
        anchor = pd.Timestamp(anchor)
        if anchor.hour not in DECISION_HOURS_UTC or anchor.minute:
            raise ValueError("anchor must be a 00/06/12/18 UTC boundary")
        warm = warmup_bars[warmup_bars.index < anchor]
        self._insert_bars(warm, is_warmup=1)
        self._meta_set("anchor", _iso(anchor))
        self._meta_set("seat_hash", self.seat["seat_hash"])
        self._meta_set("initial_equity", self.seat["initial_equity"])
        self.con.commit()
        return self._replay()

    # ------------------------------------------------------------ bars
    def _insert_bars(self, bars: pd.DataFrame, is_warmup=0):
        for t, row in bars.iterrows():
            vals = [None if pd.isna(row[c]) else float(row[c])
                    for c in ("open", "high", "low", "close", "volume")]
            is_gap = int(bool(row.get("is_gap", False))
                         or any(v is None for v in vals[:4]))
            cur = self.con.execute(
                "SELECT open,high,low,close,volume FROM bars WHERE ts=?",
                (_iso(t),)).fetchone()
            if cur is not None:
                if any((a is None) != (b is None)
                       or (a is not None and abs(a - b) > 1e-9)
                       for a, b in zip(cur, vals)):
                    # Exchanges revise closed candles (2026-12-29: Coinbase
                    # restated the 18:00 close/volume after we stored it;
                    # raising here froze Book #6 for ~20h, silently).
                    # A small revision keeps the stored bar — the values
                    # live decisions actually saw — and is recorded in
                    # meta, never silently overwritten. Anything larger
                    # than revision-scale still raises loudly.
                    def _rel(a, b):
                        return abs(a - b) / max(abs(a), 1e-9)
                    small = all(
                        a is not None and b is not None
                        and _rel(a, b) <= (0.05 if i == 4 else 0.001)
                        for i, (a, b) in enumerate(zip(cur, vals)))
                    if not small:
                        raise BarConflict(
                            f"conflicting bar at {_iso(t)}: stored {cur} "
                            f"vs new {vals} — refusing silent overwrite")
                    self._record_bar_revision(_iso(t), cur, vals)
                continue                      # identical/revised: keep stored
            self.con.execute(
                "INSERT INTO bars VALUES(?,?,?,?,?,?,?,?)",
                (_iso(t), *vals, is_gap, is_warmup))

    def _record_bar_revision(self, ts, stored, revised):
        """Audit trail for exchange candle revisions (bounded, deduped)."""
        raw = self._meta_get("bar_revisions")
        revs = json.loads(raw) if raw else []
        entry = {"ts": ts, "stored": list(stored),
                 "revised": list(revised)}
        if entry not in revs:
            revs.append(entry)
            self._meta_set("bar_revisions",
                           json.dumps(revs[-50:]))

    def bar_revisions(self) -> list:
        raw = self._meta_get("bar_revisions")
        return json.loads(raw) if raw else []

    def step_many(self, bars: pd.DataFrame) -> dict:
        """Append closed 1h bars (any count) and replay. Idempotent."""
        if not self._meta_get("anchor"):
            raise RuntimeError("book6 engine not seeded")
        if self._meta_get("seat_hash") != self.seat["seat_hash"]:
            raise SeatHashMismatch(
                "seat differs from the seat this DB was seeded with; "
                "re-seating is an explicit procedure, history is "
                "never rewritten silently")
        anchor = pd.Timestamp(self._meta_get("anchor"))
        live = bars[bars.index >= anchor]
        self._insert_bars(live, is_warmup=0)
        self.con.commit()
        return self._replay()

    def step(self, bar_ts, ohlcv) -> dict:
        idx = pd.DatetimeIndex([pd.Timestamp(bar_ts)])
        df = pd.DataFrame([ohlcv], index=idx)
        return self.step_many(df)

    # ------------------------------------------------------------ replay
    def _all_bars(self) -> pd.DataFrame:
        rows = self.con.execute(
            "SELECT ts,open,high,low,close,volume,is_gap,is_warmup "
            "FROM bars ORDER BY ts").fetchall()
        df = pd.DataFrame(rows, columns=["ts", "open", "high", "low",
                                         "close", "volume", "is_gap",
                                         "is_warmup"])
        df.index = pd.DatetimeIndex(pd.to_datetime(df.pop("ts")))
        df["is_gap"] = df["is_gap"].astype(bool)
        return df

    def _q_scorer(self):
        if self.scorer is not None:
            return self.scorer
        mf = self.seat["meta"].get("model_file")
        if not mf:
            return None
        path = self.seat_path.parent / mf
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != self.seat["meta"].get("model_sha256"):
            raise SeatHashMismatch(
                f"meta model {mf} hash mismatch — refusing to load")
        import pickle
        model = pickle.loads(path.read_bytes())
        return model.predict_q

    def _replay(self) -> dict:
        anchor = pd.Timestamp(self._meta_get("anchor"))
        bars = self._all_bars()
        live = bars[bars.index >= anchor]
        variant, mode = self.seat["variant"], self.seat["mode"]
        meta_on = "meta" in variant
        allow_shorts = not variant.endswith("longonly")
        cfg = replace(Book6Config(
            fee=self.seat["config"]["fee"],
            risk_per_r=self.seat["config"]["risk_per_r"],
            r_floor=self.seat["config"]["r_floor"],
            max_exposure=self.seat["config"]["max_exposure"],
            initial_equity=float(self.seat["initial_equity"])),
            allow_shorts=True)   # shorts handled at decision layer

        feats = bf.build_features(bars, dvol=self.dvol) if len(bars) > 200 else \
            pd.DataFrame(columns=list(FEATURES_CORE) + list(FEATURES_GATED))
        feats = feats[feats.index >= anchor] if len(feats) else feats
        # only decisions whose fill bar exists in the live window
        if len(live):
            feats = feats[feats.index <= live.index[-1]]
        else:
            feats = feats.iloc[0:0]
        signals = br.trend_signals(feats, br.RuleParams(
            donchian_hi=self.seat["rule"]["donchian_hi"],
            er72_min=self.seat["rule"]["er72_min"])) if len(feats) \
            else pd.DataFrame({"side": []}, dtype=int)

        scorer = self._q_scorer() if meta_on else None
        threshold = self.seat["meta"].get("threshold")
        decisions, trade_signals = [], {}
        for t in feats.index:
            side = int(signals.loc[t, "side"])
            q, verdict, reason = None, "flat", "no_candidate"
            if side != 0:
                if side < 0 and not allow_shorts:
                    verdict, reason = "blocked", "shorts_off"
                elif meta_on and scorer is None:
                    verdict, reason = "blocked", "no_seat_model"
                elif meta_on:
                    row = {c: (None if pd.isna(feats.loc[t, c])
                               else float(feats.loc[t, c]))
                           for c in list(FEATURES_CORE) + list(FEATURES_GATED)}
                    q = float(scorer(row))
                    if threshold is None or q <= threshold:
                        verdict, reason = "vetoed", "q_veto"
                    else:
                        verdict, reason = "pass", "q_pass"
                else:
                    verdict, reason = "pass", "rule_only"
                if verdict == "pass" and mode == "paper":
                    trade_signals[t] = side
                    verdict = "filled_or_blocked_by_policy"
                elif verdict == "pass":
                    verdict, reason = "shadow_pass", "shadow_no_fill"
            feat_row = {c: (None if c not in feats.columns
                            or pd.isna(feats.loc[t, c])
                            else round(float(feats.loc[t, c]), 6))
                        for c in list(FEATURES_CORE) + list(FEATURES_GATED)}
            decisions.append((t, side, q, threshold, verdict, reason,
                              feat_row))

        dec_df = pd.DataFrame(
            {"side": [trade_signals.get(t, 0) for t in feats.index]},
            index=feats.index) if len(feats) else \
            pd.DataFrame({"side": []}, dtype=int)
        aux = bt.aux_from_features(feats) if len(feats) else None
        live_bt = live.drop(columns=["is_warmup"])
        res = bt.run_backtest(live_bt, dec_df, cfg, aux=aux) \
            if len(live_bt) else None

        # persist derived state deterministically (replace, one txn)
        c = self.con
        c.execute("DELETE FROM decisions")
        c.execute("DELETE FROM fills")
        c.execute("DELETE FROM trades")
        c.execute("DELETE FROM equity")
        for t, side, q, thr, verdict, reason, feat_row in decisions:
            c.execute("INSERT INTO decisions VALUES(?,?,?,?,?,?,?)",
                      (_iso(t), side, q, thr, verdict, reason,
                       json.dumps(feat_row)))
        equity = float(self.seat["initial_equity"])
        cash, btc_qty, position = equity, 0.0, None
        last_price = None
        if res is not None:
            for _, f in res.fills.iterrows():
                c.execute("INSERT OR IGNORE INTO fills VALUES(?,?,?,?,?)",
                          (_iso(f["time"]), f["kind"],
                           float(f["qty_signed"]), float(f["price"]),
                           float(f["fee"])))
            for _, tr in res.trades.iterrows():
                c.execute("INSERT INTO trades VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                          (_iso(tr["decision_time"]), _iso(tr["entry_time"]),
                           _iso(tr["exit_time"]), int(tr["side"]),
                           float(tr["entry_price"]), float(tr["exit_price"]),
                           float(tr["qty"]), int(tr["tranches"]),
                           float(tr["r_multiple"]), float(tr["net_pnl"]),
                           float(tr["fees"]), tr["exit_reason"]))
            # cash/btc path from fills, marked at each live close
            fills_by_ts = {}
            for _, f in res.fills.iterrows():
                fills_by_ts.setdefault(_iso(f["time"]), []).append(f)
            run_cash, run_btc = equity, 0.0
            for t, row in live.iterrows():
                for f in fills_by_ts.get(_iso(t), []):
                    run_cash += -float(f["qty_signed"]) * float(f["price"]) \
                        - float(f["fee"])
                    run_btc += float(f["qty_signed"])
                price = None if pd.isna(row["close"]) else float(row["close"])
                if price is not None:
                    last_price = price
                mark = run_cash + run_btc * (last_price or 0.0)
                c.execute("INSERT INTO equity VALUES(?,?,?,?,?)",
                          (_iso(t), mark, run_cash, run_btc, price))
            equity = float(res.equity.iloc[-1]) if len(res.equity) else equity
            cash, btc_qty = run_cash, run_btc
            if res.open_position:
                p = res.open_position
                position = {
                    "side": int(p["side"]),
                    "entry_time": _iso(p["entry_time"]),
                    "entry_price": float(p["entry_price"]),
                    "qty": float(p["qty_signed"]),
                    "tranches": int(p["tranches"]),
                    "r_frac": float(p["r_frac"]),
                    "stop_price": float(p["stop"]),
                }
        c.commit()

        summary = {
            "book": 6, "mode": mode, "variant": variant,
            "anchor": _iso(anchor),
            "last_processed": _iso(live.index[-1]) if len(live) else None,
            "equity": round(equity, 2), "cash": round(cash, 2),
            "btc": btc_qty, "btc_price": last_price,
            "position": position,
            "n_decisions": len(decisions),
            "n_candidates": sum(1 for d in decisions if d[1] != 0),
            "n_fills": int(len(res.fills)) if res is not None else 0,
            "n_trades": int(len(res.trades)) if res is not None else 0,
            "blocked": res.blocked if res is not None else {},
            "seat_hash": self.seat["seat_hash"],
            "g1_verdict": self.seat["g1"]["verdict"],
            "bar_revisions": len(self.bar_revisions()),
        }
        self._write_state(summary)
        return summary

    def _write_state(self, summary):
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(summary, indent=1))
        os.replace(tmp, self.state_path)

    # ------------------------------------------------------------ reads
    def decisions(self):
        rows = self.con.execute(
            "SELECT decision_ts,side,q,threshold,verdict,reason,"
            "features_json FROM decisions ORDER BY decision_ts").fetchall()
        return [{"decision_ts": r[0], "side": r[1], "q": r[2],
                 "threshold": r[3], "verdict": r[4], "reason": r[5],
                 "features": json.loads(r[6])} for r in rows]

    def status(self):
        if self.state_path.exists():
            return json.loads(self.state_path.read_text())
        return {"book": 6, "status": "not_seeded"}


def _cli(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="book6.engine")
    ap.add_argument("cmd", choices=["seed", "step-cache", "status",
                                    "write-seat"])
    args = ap.parse_args(argv)
    if args.cmd == "write-seat":
        DEFAULT_SEAT.parent.mkdir(parents=True, exist_ok=True)
        DEFAULT_SEAT.write_text(json.dumps(default_seat(), indent=1))
        print(f"wrote {DEFAULT_SEAT}")
        return
    from book6 import data as _bd
    dvol = _bd.load_dvol() if _bd.DVOL_CSV.exists() else None
    eng = Book6Engine(dvol=dvol)
    if args.cmd == "status":
        print(json.dumps(eng.status(), indent=1))
        return
    from book6 import data as bd
    bars = bd.load_bars()
    if args.cmd == "seed":
        # anchor: last 6h boundary at least 24h before the cache end,
        # so the local proof steps real recent bars in shadow.
        anchor = (bars.index[-1] - pd.Timedelta(hours=24)).floor("6h")
        warm = bars[(bars.index < anchor)
                    & (bars.index >= anchor - pd.Timedelta(days=400))]
        print(json.dumps(eng.seed(warm, anchor), indent=1))
        live = bars[bars.index >= anchor]
        print(json.dumps(eng.step_many(live), indent=1))
    elif args.cmd == "step-cache":
        print(json.dumps(eng.step_many(bars), indent=1))


if __name__ == "__main__":
    _cli()

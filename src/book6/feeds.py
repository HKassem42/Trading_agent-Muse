"""Book #6 feed generator (stage 5): feeds/book6/*.json.

Shapes mirror the other books' compact feeds (src/dashboards/
compact.py) so a desk can consume them the same way:
  snapshot  as_of/status/equity/cash/btc/position/entry/stop/... +
            desk identity, g1 record, q gate, trial ledger, proof
  ledger    {"ledger": [[ts, side, price, qty, fee]...] newest first,
             "closed": [[close_ts, qty, pnl]...]}
  market0/1 {"start": epoch_s, "step": 3600,
             "candles": [[o,h,l,c,v]...] positional} (48+48)
  vision    {"ts", "p_up": null, "q", "f": [[key,label,value,raw]...]}
  race      b6 vs placebo (simulated random-entry, labeled) vs
            champions (Book #5, read-only) vs buy-and-hold

Blank-not-fake throughout: no meta model -> q/p_up null; no trades ->
win_rate null; missing champion DB -> champ equity null. Every feed
is bounded (<12KB) by construction: curves downsampled, rows capped.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from book6 import backtester as bt
from book6 import features as bf
from book6.config import FEATURES_CORE, FEATURES_GATED, Book6Config
from book6.engine import ROOT

FEED_DIR = ROOT / "feeds" / "book6"
TRIAL_LEDGER = ROOT / "data" / "book6" / "trial_ledger.json"
CHAMP_DB = ROOT / "data" / "paper_champ.db"

LABELS = {
    "ha6_run": "HA 6h run", "ha6_body": "HA 6h body",
    "ha6_flips24": "HA 6h flips (24)", "ha1d_run": "HA 1d run",
    "ha1d_body": "HA 1d body", "ha1d_flips24": "HA 1d flips (24)",
    "ema24_dist_atr": "EMA24 distance (ATR)",
    "ema72_dist_atr": "EMA72 distance (ATR)",
    "ema168_dist_atr": "EMA168 distance (ATR)",
    "donchian72_pos": "Donchian 72h position", "er24": "Efficiency 24h",
    "er72": "Efficiency 72h", "ret1_volnorm": "Return 1h (vol-norm)",
    "ret4_volnorm": "Return 4h (vol-norm)",
    "ret24_volnorm": "Return 24h (vol-norm)",
    "ret72_volnorm": "Return 72h (vol-norm)", "rsi6h": "RSI 6h",
    "rsi1d": "RSI 1d", "rv24_pct": "Realized vol 24h pct",
    "rv168_pct": "Realized vol 168h pct", "rv_ratio": "Vol ratio",
    "atr_over_fee": "ATR / fee", "vol_z_how": "Volume z (hour-of-week)",
    "cal_sin": "Calendar sin", "cal_cos": "Calendar cos",
    "dvol_z": "DVOL z (gated)", "dvol_chg_24h": "DVOL change 24h (gated)",
}


def _clean(x):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return None
    return x


def _downsample(pairs, cap=49):
    pairs = list(pairs)
    if len(pairs) <= cap:
        return pairs
    idx = np.linspace(0, len(pairs) - 1, cap).round().astype(int)
    return [pairs[i] for i in sorted(set(idx))]


def _desk(eng):
    return {"book": 6, "name": eng.seat["name"],
            "color": eng.seat["color"], "variant": eng.seat["variant"],
            "mode": eng.seat["mode"]}


def _trial_ledger(path):
    if path is None or not Path(path).exists():
        return {"count": None, "max": 150}
    return {"count": len(json.loads(Path(path).read_text())), "max": 150}


def _proof(eng, summary, trades):
    anchor = pd.Timestamp(summary["anchor"])
    last = summary["last_processed"]
    days = ((pd.Timestamp(last) - anchor).total_seconds() / 86400
            if last else 0.0)
    rs = [t[8] for t in trades]
    return {
        "forward_days": round(days, 2),
        "provisional_crown_days": 45,
        "closed_trades": len(trades),
        "expectancy_r": round(float(np.mean(rs)), 4) if rs else None,
        "total_r": round(float(np.sum(rs)), 4) if rs else None,
        "luck_line_dsr": eng.seat["g1"]["dsr_gate"],
        "dsr_approx": eng.seat["g1"]["dsr_approx"],
        "note": "Forward proof counts from the seat anchor; "
                "provisional by Kass ruling, G1 record stands.",
    }


def build_all(eng, trial_ledger_path=TRIAL_LEDGER, champ_db=CHAMP_DB):
    summary = eng.status()
    con = eng.con
    fills = con.execute(
        "SELECT ts,kind,qty_signed,price,fee FROM fills "
        "ORDER BY ts DESC LIMIT 24").fetchall()
    trades = con.execute(
        "SELECT decision_ts,entry_ts,exit_ts,side,entry_price,"
        "exit_price,qty,tranches,r_multiple,net_pnl,fees,exit_reason "
        "FROM trades ORDER BY exit_ts").fetchall()
    equity_rows = con.execute(
        "SELECT ts,equity,price FROM equity ORDER BY ts").fetchall()
    decisions = eng.decisions()
    last_dec = decisions[-1] if decisions else None
    pos = summary.get("position")
    wins = [t for t in trades if t[9] > 0]

    curve = _downsample(
        [{"t": r[0], "equity": round(r[1], 2)} for r in equity_rows])
    if not curve:
        curve = [{"t": summary["anchor"],
                  "equity": summary["equity"]}]
    peak = max([r[1] for r in equity_rows], default=summary["equity"])
    dd_now = (summary["equity"] / peak - 1) * 100 if peak else None

    snapshot = {
        "as_of": summary.get("last_processed"),
        "status": summary["mode"],
        "desk": _desk(eng),
        "btc_price": _clean(summary.get("btc_price")),
        "equity": summary["equity"], "cash": summary["cash"],
        "btc": summary["btc"],
        "btc_value": round(summary["btc"] * summary["btc_price"], 2)
        if summary.get("btc_price") else None,
        "position": pos["side"] if pos else None,
        "entry_price": pos["entry_price"] if pos else None,
        "stop_price": pos["stop_price"] if pos else None,
        "stop_anchor": None, "stop_trailing": None,
        "unrealized_pct": None,
        "day_pnl": None, "day_reward": None,
        "agent_stance": ("SHADOW — observing, no fills (G1 failed, "
                         "awaiting Kass ruling)"
                         if summary["mode"] == "shadow" else "PAPER"),
        "mode": summary["mode"], "variant": summary["variant"],
        "anchor": summary["anchor"],
        "q": last_dec["q"] if last_dec else None,
        "q_threshold": last_dec["threshold"] if last_dec else None,
        "q_coverage": eng.seat["meta"].get("coverage"),
        "last_decision": ({k: last_dec[k] for k in
                           ("decision_ts", "side", "q", "verdict",
                            "reason")} if last_dec else None),
        "n_decisions": summary["n_decisions"],
        "n_candidates": summary["n_candidates"],
        "g1": eng.seat["g1"],
        "trial_ledger": _trial_ledger(trial_ledger_path),
        "proof": _proof(eng, summary, trades),
        "trade_stats": {
            "n_trades": len(trades),
            "win_rate": round(len(wins) / len(trades), 4)
            if trades else None,
            "net_pnl": round(sum(t[9] for t in trades), 2)
            if trades else None,
            "fees": round(sum(t[10] for t in trades), 2)
            if trades else None,
        },
        "equity_curve": curve,
        "dd_now": round(dd_now, 4) if dd_now is not None else None,
        "seat_hash": summary["seat_hash"][:16],
    }

    ledger = {
        "desk": _desk(eng),
        "ledger": [[r[0], r[1], round(r[3], 2), round(r[2], 6),
                    round(r[4], 2)] for r in fills],
        "closed": [[t[2], round(t[6], 6), round(t[9], 2)]
                   for t in trades[-12:]],
        "trades": [{"entry_ts": t[1], "exit_ts": t[2], "side": t[3],
                    "entry_price": t[4], "exit_price": t[5],
                    "r_multiple": round(t[8], 4),
                    "net_pnl": round(t[9], 2), "exit_reason": t[11]}
                   for t in trades[-12:]][::-1],
    }

    bars = eng._all_bars()
    live = bars[bars["is_warmup"] == 0].tail(96)
    candles = [[int(round(r["open"])), int(round(r["high"])),
                int(round(r["low"])), int(round(r["close"])),
                int(round(r["volume"]))] if not r["is_gap"]
               else [None] * 5
               for _, r in live.iterrows()]
    start = int(live.index[0].timestamp()) if len(live) else None
    half = len(candles) // 2
    market0 = {"start": start, "step": 3600, "candles": candles[:half]}
    market1 = {"start": start + half * 3600 if start else None,
               "step": 3600, "candles": candles[half:],
               "markers": [], "entry_price": snapshot["entry_price"],
               "stop_price": snapshot["stop_price"]}

    f_rows = []
    feats = last_dec["features"] if last_dec else {}
    for key in list(FEATURES_CORE) + list(FEATURES_GATED):
        v = _clean(feats.get(key))
        f_rows.append([key, LABELS[key],
                       round(v, 4) if v is not None else None,
                       round(v, 4) if v is not None else None])
    vision = {"ts": last_dec["decision_ts"] if last_dec else None,
              "desk": _desk(eng), "p_up": None,
              "q": last_dec["q"] if last_dec else None,
              "threshold": last_dec["threshold"] if last_dec else None,
              "side": last_dec["side"] if last_dec else None,
              "verdict": last_dec["verdict"] if last_dec else None,
              "f": f_rows}

    race = _race(eng, summary, equity_rows, champ_db)
    return {"snapshot": snapshot, "ledger": ledger,
            "market0": market0, "market1": market1,
            "vision": vision, "race": race}


def _race(eng, summary, equity_rows, champ_db):
    anchor = pd.Timestamp(summary["anchor"])
    base = float(eng.seat["initial_equity"])
    b6_curve = _downsample([[r[0], round(r[1], 2)] for r in equity_rows])

    # buy & hold from anchor close
    bh_curve, bh_eq = [], None
    priced = [(r[0], r[2]) for r in equity_rows if r[2]]
    if priced:
        p0 = priced[0][1]
        bh_curve = _downsample(
            [[t, round(base * p / p0, 2)] for t, p in priced])
        bh_eq = bh_curve[-1][1] if bh_curve else None

    # placebo: simulated random-entry through the same exit policy,
    # seeded, candidate rate/long share from stage-3 record. Labeled.
    placebo_curve, placebo_eq = [], None
    bars = eng._all_bars()
    live = bars[bars.index >= anchor].drop(columns=["is_warmup"])
    if len(live) > 0:
        feats = bf.build_features(bars)
        feats = feats[(feats.index >= anchor)
                      & (feats.index <= live.index[-1])]
        if len(feats):
            rng = np.random.default_rng(eng.seat["placebo"]["seed"])
            u = rng.random(len(feats))
            rate = eng.seat["placebo"]["candidate_rate"]
            long_share = eng.seat["placebo"]["long_share"]
            sides = np.where(u < rate * long_share, 1,
                             np.where(u < rate, -1, 0))
            dec = pd.DataFrame({"side": sides}, index=feats.index)
            res = bt.run_backtest(
                live, dec, Book6Config(initial_equity=base),
                aux=bt.aux_from_features(feats))
            placebo_curve = _downsample(
                [[t.strftime("%Y-%m-%dT%H:%M:%S"), round(float(v), 2)]
                 for t, v in res.equity.items()])
            placebo_eq = placebo_curve[-1][1] if placebo_curve else None

    # champions (Book #5) read-only, rebased to $100k at anchor
    champ_curve, champ_eq = [], None
    if champ_db is not None and Path(champ_db).exists():
        try:
            con = sqlite3.connect(f"file:{champ_db}?mode=ro", uri=True)
            rows = con.execute(
                "SELECT ts,equity FROM equity ORDER BY ts").fetchall()
            con.close()
            rows = [(pd.Timestamp(t), e) for t, e in rows]
            before = [e for t, e in rows if t <= anchor]
            after = [(t, e) for t, e in rows if t > anchor]
            ref = before[-1] if before else (after[0][1] if after else None)
            if ref:
                champ_curve = _downsample(
                    [[t.strftime("%Y-%m-%dT%H:%M:%S"),
                      round(base * e / ref, 2)] for t, e in after])
                champ_eq = champ_curve[-1][1] if champ_curve else None
        except sqlite3.Error:
            champ_curve, champ_eq = [], None

    def head(eq):
        return {"eq": eq,
                "pnl": round(eq - base, 2) if eq is not None else None,
                "pct": round((eq / base - 1) * 100, 3)
                if eq is not None else None}

    return {
        "start": summary["anchor"], "desk": _desk(eng),
        "b6": {"label": f"Book #6 ({summary['mode']}, {summary['variant']})",
               **head(summary["equity"]), "curve": b6_curve},
        "placebo": {"label": "Random-entry placebo (simulated, same "
                             "exits/fees, seed 6)",
                    **head(placebo_eq), "curve": placebo_curve},
        "champ": {"label": "Book #5 Champions (Era 3, rebased)",
                  **head(champ_eq), "curve": champ_curve},
        "bh": {"label": "Buy & Hold BTC ($100k at anchor)",
               **head(bh_eq), "curve": bh_curve},
    }


def write_feeds(eng, out_dir=FEED_DIR, **kw):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, payload in build_all(eng, **kw).items():
        p = out_dir / f"{name}.json"
        p.write_text(json.dumps(payload, indent=1))
        paths.append(p)
    return paths


if __name__ == "__main__":
    from book6.engine import Book6Engine
    for p in write_feeds(Book6Engine()):
        print(p, p.stat().st_size)

"""Train + pin the final Book #6 gatekeeper (one-shot seating).

Full pre-lockbox dev set, stage-4 spec verbatim. Writes
models/book6_seat/meta_gate.pkl + updates seat.json (provisional,
Kass ruling 2026-12-18 23:11 EST, G1 fail recorded, shorts OFF).
Refuses to overwrite an already-seated model.
"""
from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from book6 import backtester as bt, data as bd, features as bf, meta, rule
from book6.config import DESIGN_START, FEATURES_CORE, FEATURES_GATED, Book6Config
from book6.engine import seat_hash, ROOT
from book6.seat_model import SeatedGate

ANCHOR = "2026-12-19T06:00:00"   # next 6h boundary after Kass ruling
LABEL_HORIZON_DAYS = 60


def main() -> dict:
    seat_path = ROOT / "models" / "book6_seat" / "seat.json"
    model_path = ROOT / "models" / "book6_seat" / "meta_gate.pkl"
    if model_path.exists():
        raise SystemExit("meta_gate.pkl already seated; refusing overwrite")
    manifest = json.loads((ROOT / "data" / "book6" / "manifest.json").read_text())
    lockbox_start = pd.Timestamp(manifest["lockbox_start"])
    bars_all = bd.load_bars()
    dev_bars, _ = bd.lockbox_split(bars_all[bars_all.index >= DESIGN_START],
                                   lockbox_start)
    warm_bars, _ = bd.lockbox_split(bars_all[bars_all.index >= "2017-01-01"],
                                    lockbox_start)
    feats_all = bf.build_features(warm_bars, dvol=bd.load_dvol())
    feats = feats_all[(feats_all.index >= DESIGN_START)
                      & (feats_all.index < lockbox_start)]
    assert feats.index.max() < lockbox_start
    aux = bt.aux_from_features(feats)
    cfg = Book6Config()
    signals = rule.trend_signals(feats)
    cand_pos = np.where(signals["side"].to_numpy() != 0)[0]
    assert (signals["side"] == 1).sum() == 460
    assert (signals["side"] == -1).sum() == 298
    rows = []
    for pos in cand_pos:
        t = feats.index[pos]
        end = min(t + pd.Timedelta(days=LABEL_HORIZON_DAYS), lockbox_start)
        sl = dev_bars[(dev_bars.index >= t) & (dev_bars.index < end)]
        out = bt.candidate_trade(sl, t, int(signals["side"].iloc[pos]), cfg,
                                 sigma24_har=float(aux["sigma24_har"].loc[t]),
                                 atr=float(aux["atr"].loc[t]))
        if out is None or out["exit_reason"] == "end":
            continue                      # truncated: excluded (stage 4)
        rows.append({"pos": int(pos), "time": t,
                     "side": int(signals["side"].iloc[pos]),
                     "y": int(out["win"]), "r": float(out["r_multiple"]),
                     "exit_time": pd.Timestamp(out["exit_time"])})
    cand = pd.DataFrame(rows)
    X = feats[list(FEATURES_CORE) + list(FEATURES_GATED)].to_numpy(float)
    X = np.column_stack([X[cand["pos"].to_numpy()],
                         np.isnan(feats["dvol_z"].to_numpy(float)
                                  [cand["pos"].to_numpy()]).astype(float)])
    gate = meta.fit_gate(X, cand["y"].to_numpy(), cand["r"].to_numpy(),
                         cand["time"], cand["exit_time"])
    seated = SeatedGate({k: v for k, v in gate.items()
                         if k not in ("oof_raw", "oof_cal")})
    blob = pickle.dumps(seated, protocol=4)
    model_path.write_bytes(blob)
    digest = hashlib.sha256(blob).hexdigest()

    seat = json.loads(seat_path.read_text())
    seat.update({
        "name": "Book #6 — 6h trend + meta gate (provisional, shorts off)",
        "variant": "A+meta-longonly", "mode": "paper", "anchor": ANCHOR,
        "status": "provisional-by-Kass-ruling",
        "seated": {"by": "Kass ruling", "at": "2026-12-18T23:11:38-05:00",
                   "note": "Seated provisional despite G1 FAIL "
                           "(DSR ~0.74 < 0.95); proof meter/luck line "
                           "stay honest. Book #6 is the crown-following "
                           "book; Book #5 locked Era 3."},
        "shorts": {"enabled": False,
                   "rule": "pre-declared: CPCV short expectancy "
                           "-0.147R <= 0 -> shorts OFF in v1"},
    })
    seat["meta"] = {
        "model_file": "meta_gate.pkl", "model_sha256": digest,
        "threshold": gate["threshold"], "p_break": gate["p_break"],
        "q_quantile_88": gate["q_quantile"],
        "coverage": meta.COVERAGE, "margin": meta.MARGIN,
        "models": ["ridge", "et"], "seeds": list(meta.SEEDS),
        "n_train_candidates": gate["n_train"],
        "train_win_rate": gate["train_win_rate"],
        "oof_auc": gate["oof_auc"],
        "train_span": [str(feats.index.min()), str(feats.index.max())],
        "lockbox_start": str(lockbox_start),
        "note": "Final gate trained on full pre-lockbox dev set per "
                "stage-4 spec; Platt on purged inner OOF.",
    }
    seat["g1"]["note"] = ("DSR leg failed; gate selection indistinguishable "
                          "from shuffled labels. Kass seated provisional "
                          "2026-12-18 23:11 EST despite the fail.")
    seat["seat_policy"]["rule"] = (
        "Crown-following book (Kass 2026-12-18): seat re-pins on a "
        "recorded crowning ruling; never auto-follows a nightly "
        "challenger. Provisional seat by Kass ruling despite G1 fail; "
        "45 forward days beating placebo = provisional crown proof. "
        "Book #5 stays locked on Era 3 (driver 153 + eyes 152).")
    seat["seat_hash"] = seat_hash(seat)
    seat_path.write_text(json.dumps(seat, indent=1))
    out = {"model_sha256": digest, "seat_hash": seat["seat_hash"],
           "threshold": gate["threshold"], "p_break": gate["p_break"],
           "q88": gate["q_quantile"], "n_train": gate["n_train"],
           "oof_auc": gate["oof_auc"], "anchor": ANCHOR}
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main()

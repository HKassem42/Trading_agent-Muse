"""Book #6 shorts add-on — PRE-REGISTERED 2026-12-18 23:30 EST
(Kass add-on: "plan for shorts ON — make money up AND down") BEFORE
any shorts-variant evaluation and before batch-1 challenger results
were seen (batch 1 was still in its first fit set; only candidate
pool counts were known).

Context: seated provisional is long-only because mirrored shorts
lost -0.147R/trade in stage 3 (drift + fee asymmetry + crash-vol
clustering; improvement-program-muse.md). Question: can EXTREME-only,
asymmetric shorts earn re-entry on top of the seated long book?

Design frozen here — exactly 3 variants, each ONE ledger trial.
Longs are EXACTLY seated in all three (binary ridge+ET meta, 12%
coverage threshold max(p_break+0.04, q88 inner-OOF), full size,
seated exits). Shorts are added only when ALL of:
  - meta q clears a HIGHER bar than longs (per split, train-only):
    S1/S2: q > max(p_break + 0.08, 95th pct calibrated inner-OOF q)
           (5% coverage bar, double the long margin)
    S3:    q > max(p_break + 0.12, 97th pct calibrated inner-OOF q)
           (3% coverage bar, triple the long margin)
  - extreme efficiency: er72 >= 0.45 (S1/S2) / >= 0.55 (S3),
    vs 0.30 candidate floor (feature at decision T, causal)
  - vol filter: rv24_pct <= 0.80 (not top-quintile realized vol —
    shorts cluster in crashes where cost/R is worst; NaN fails)
  - HALF size: short qty and pyramid tranches at 0.5x; R multiples
    stay in full-risk units (config.short_size_frac) so combined
    totals are honest.
Exits: S1 seated exits for shorts; S2/S3 faster short exits —
trail 1.0xATR past +2R (vs 2.0) and stale exit at 48h if < +0.5R
(vs 96h); BE ratchet, pyramid levels, stop, cooldown, breaker
unchanged. Long exits never change.

Evaluation identical to batch 1: nested CPCV 66 splits / 11 paths,
meta refit per split (seated spec; refit is machinery, champion
paths from ledger trial 22, median +0.497R), fees 0.15%/side,
lockbox from 2026-06-19 sliced off and never read. Reported per
variant: combined CPCV median/mean path expectancy, paths
positive, paired paths >= champion, path-0 combined n/total
R/expectancy/2021+/turnover/max-trade-share, AND short-side
separately on path 0: n shorts passed/traded, short expectancy R
(full-risk units and per-unit-size), short total R, short 2021+
expectancy+n, long-side path-0 for reference. Net-positive design
= combined median > champion AND short-side path-0 expectancy > 0
AND short 2021+ > 0 (reported plainly either way).

Null: if a variant's combined CPCV median beats the champion
median, shuffled-label null 100 draws path 0 (full refit, same
variant rules), p as in batch 1; 1 ledger trial. Crown-eligible
uses the batch-1 rule unchanged. Nothing seats/touches production.

Run AFTER batch 1 finishes (single ledger writer):
  PYTHONPATH=src .venv/bin/python -m book6.challenger_shorts
Writes data/book6/challenger_shorts_results.json incrementally.
"""
from __future__ import annotations

import json
import multiprocessing as mp
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from book6 import backtester as bt
from book6 import cpcv, data as bd, features as bf, meta, rule
from book6.challenger1 import crown_eligible
from book6.config import DESIGN_START, FEATURES_CORE, FEATURES_GATED, Book6Config
from book6.stage3 import pool_paths, summarize_trades
from book6.stage4 import _test_candidates, _train_candidates

ROOT = Path(__file__).resolve().parents[2]
LEDGER_PATH = ROOT / "data" / "book6" / "trial_ledger.json"
RESULTS_PATH = ROOT / "data" / "book6" / "challenger_shorts_results.json"
WARMUP_START = "2017-01-01"
LABEL_HORIZON_DAYS = 60
N_NULL = 100

VARIANTS = {
    "shorts_s1": {"short_coverage": 0.05, "short_margin": 0.08,
                  "er72_min_short": 0.45, "rv24_pct_max": 0.80,
                  "short_size_frac": 0.5, "short_trail_atr_mult": None,
                  "short_stale_hours": None},
    "shorts_s2": {"short_coverage": 0.05, "short_margin": 0.08,
                  "er72_min_short": 0.45, "rv24_pct_max": 0.80,
                  "short_size_frac": 0.5, "short_trail_atr_mult": 1.0,
                  "short_stale_hours": 48.0},
    "shorts_s3": {"short_coverage": 0.03, "short_margin": 0.12,
                  "er72_min_short": 0.55, "rv24_pct_max": 0.80,
                  "short_size_frac": 0.5, "short_trail_atr_mult": 1.0,
                  "short_stale_hours": 48.0},
}

G: dict = {}


def short_pass_mask(sides, q, long_thr, short_thr, er72, rv24_pct,
                    variant: dict) -> np.ndarray:
    """Passed candidates: longs at seated bar; shorts at higher bar +
    extreme-efficiency + vol filter (NaN filter values fail)."""
    sides = np.asarray(sides)
    q = np.asarray(q, float)
    er72 = np.asarray(er72, float)
    rv = np.asarray(rv24_pct, float)
    long_pass = (sides == 1) & (q > long_thr)
    short_pass = (sides == -1) & (q > short_thr) \
        & (er72 >= variant["er72_min_short"]) \
        & (rv <= variant["rv24_pct_max"])
    return long_pass | short_pass


def thresholds(fit: dict, variant: dict) -> tuple[float, float]:
    oof = fit["oof"][~np.isnan(fit["oof"])]
    long_thr = meta.gate_threshold(
        fit["p_break"], meta.MARGIN, meta.coverage_quantile(oof, 0.12))
    short_thr = meta.gate_threshold(
        fit["p_break"], variant["short_margin"],
        meta.coverage_quantile(oof, variant["short_coverage"]))
    return long_thr, short_thr


# ------------------------------------------------------------------ workers
def _label_task(cand_pos: int):
    feats, bars, aux = G["feats"], G["dev_bars"], G["aux"]
    t = feats.index[cand_pos]
    side = int(G["signals"]["side"].iloc[cand_pos])
    end = min(t + pd.Timedelta(days=LABEL_HORIZON_DAYS), G["lockbox_start"])
    sl = bars[(bars.index >= t) & (bars.index < end)]
    out = bt.candidate_trade(sl, t, side, G["cfg"],
                             sigma24_har=float(aux["sigma24_har"].loc[t]),
                             atr=float(aux["atr"].loc[t]))
    if out is None:
        return cand_pos, None
    return cand_pos, {"y": int(out["win"]), "r": float(out["r_multiple"]),
                      "exit_time": str(out["exit_time"]),
                      "truncated": bool(out["exit_reason"] == "end")}


def _fit_task(task):
    tr, te, y_over = task
    cand = G["cand"]
    y = cand["y"].to_numpy(int)[tr] if y_over is None else np.asarray(y_over)
    gate = meta.fit_gate(G["X"][tr], y, cand["r"].to_numpy(float)[tr],
                         cand["time"].iloc[tr], cand["exit_time"].iloc[tr])
    q = meta.predict_gate(gate, G["X"][te]) if len(te) else np.array([])
    return {"score": q, "oof": gate["oof_cal"], "p_break": gate["p_break"],
            "oof_auc": gate["oof_auc"]}


def _bt_task(task):
    passed_idx, variant = task
    cand, feats = G["cand"], G["feats"]
    side = np.zeros(len(feats), int)
    for ci in passed_idx:
        side[int(cand["pos"].iloc[ci])] = int(cand["side"].iloc[ci])
    nz = np.where(side != 0)[0]
    if len(nz) == 0:
        return pd.DataFrame(columns=["r_multiple", "side", "net_pnl",
                                     "decision_time"])
    cfg = replace(G["cfg"], allow_shorts=True,
                  short_size_frac=variant["short_size_frac"],
                  short_trail_atr_mult=variant["short_trail_atr_mult"],
                  short_stale_hours=variant["short_stale_hours"])
    dec = pd.DataFrame({"side": side[nz[0]:nz[-1] + 1]},
                       index=feats.index[nz[0]:nz[-1] + 1])
    aux = G["aux"].loc[dec.index]
    t0, t1 = dec.index[0], dec.index[-1] + pd.Timedelta(days=60)
    bars = G["dev_bars"][(G["dev_bars"].index >= t0)
                         & (G["dev_bars"].index < t1)]
    res = bt.run_backtest(bars, dec, cfg, aux=aux)
    if res.open_position is not None:
        dec_full = pd.DataFrame({"side": side}, index=feats.index)
        res = bt.run_backtest(G["dev_bars"], dec_full, cfg, aux=G["aux"])
    return res.trades


def main() -> dict:
    manifest = json.loads((ROOT / "data" / "book6" / "manifest.json")
                          .read_text())
    lockbox_start = pd.Timestamp(manifest["lockbox_start"])
    bars_all = bd.load_bars()
    dev_bars, _lb = bd.lockbox_split(
        bars_all[bars_all.index >= DESIGN_START], lockbox_start)
    warm_bars, _ = bd.lockbox_split(
        bars_all[bars_all.index >= WARMUP_START], lockbox_start)
    del bars_all, _lb
    feats_all = bf.build_features(warm_bars, dvol=bd.load_dvol())
    feats = feats_all[(feats_all.index >= DESIGN_START)
                      & (feats_all.index < lockbox_start)]
    assert feats.index.max() < lockbox_start
    assert dev_bars.index.max() < lockbox_start
    aux = bt.aux_from_features(feats)
    cfg = Book6Config()
    n = len(feats)
    dev_months = (feats.index.max() - feats.index.min()).days / 30.4375
    signals = rule.trend_signals(feats)
    cand_pos = np.where(signals["side"].to_numpy() != 0)[0]
    assert int((signals["side"] == 1).sum()) == 460
    assert int((signals["side"] == -1).sum()) == 298
    X_all = feats[list(FEATURES_CORE) + list(FEATURES_GATED)].to_numpy(float)
    X_all = np.column_stack(
        [X_all, np.isnan(feats["dvol_z"].to_numpy(float)).astype(float)])
    X = X_all[cand_pos]
    G.update(feats=feats, dev_bars=dev_bars, aux=aux, cfg=cfg,
             signals=signals, lockbox_start=lockbox_start, X=X)

    ledger = cpcv.TrialLedger(LEDGER_PATH)
    entries = ledger.entries()
    champ = next(e for e in entries if e["trial_id"] == 22)
    champ_paths = champ["metrics"]["path_expectancy_r"]
    champ_median = champ["metrics"]["median_expectancy_r"]
    recorded = {e["description"] for e in entries}
    results = json.loads(RESULTS_PATH.read_text()) \
        if RESULTS_PATH.exists() else {}
    results.setdefault("variants", {})

    def save():
        RESULTS_PATH.write_text(json.dumps(results, indent=1, default=str))

    def record(desc, config, metrics):
        if desc in recorded:
            print("ledger skip (already recorded):", desc, flush=True)
            return -1
        recorded.add(desc)
        return ledger.record(desc, config, metrics)

    pool = mp.get_context("fork").Pool(4)
    label_out = dict(pool.map(_label_task, cand_pos.tolist()))
    rows = []
    for pos in cand_pos:
        lab = label_out[int(pos)]
        rows.append({"pos": int(pos), "time": feats.index[pos],
                     "side": int(signals["side"].iloc[pos]),
                     "y": lab["y"] if lab else None,
                     "r": lab["r"] if lab else None,
                     "exit_time": pd.Timestamp(lab["exit_time"])
                     if lab else pd.NaT,
                     "truncated": lab["truncated"] if lab else True})
    cand = pd.DataFrame(rows)
    G["cand"] = cand
    er72_cand = feats["er72"].to_numpy(float)[cand_pos]
    rv_cand = feats["rv24_pct"].to_numpy(float)[cand_pos]
    pool.close(); pool.join()
    pool = mp.get_context("fork").Pool(4)

    splits = cpcv.cpcv_splits(n)
    groups = cpcv.make_groups(n, 12)
    group_intervals = [(feats.index[g[0]], feats.index[g[-1]])
                       for g in groups]
    paths_idx = cpcv.cpcv_paths()
    path0_ids = paths_idx[0]
    tt = []
    for s in splits:
        intervals = [group_intervals[g] for g in s.test_groups]
        tt.append((_train_candidates(cand, s.train_idx, intervals),
                   _test_candidates(cand, s.test_idx)))
    fits = pool.map(_fit_task, [(tr, te, None) for tr, te in tt])

    def passed_for(fit, te, variant):
        long_thr, short_thr = thresholds(fit, variant)
        mask = short_pass_mask(cand["side"].to_numpy()[te], fit["score"],
                               long_thr, short_thr, er72_cand[te],
                               rv_cand[te], variant)
        return te[mask]

    for key, variant in VARIANTS.items():
        desc = f"challenger1 shorts add-on {key} extreme asymmetric CPCV"
        if key in results["variants"] and desc in recorded:
            print("skip done:", key, flush=True)
            continue
        passed_per_split = [passed_for(fit, te, variant)
                            for fit, (tr, te) in zip(fits, tt)]
        split_trades = pool.map(_bt_task,
                                [(p, variant) for p in passed_per_split])
        pooled = pool_paths([[split_trades[i] for i in p]
                             for p in paths_idx])
        path0_trades = pd.concat(
            [split_trades[i] for i in path0_ids if len(split_trades[i])]) \
            if any(len(split_trades[i]) for i in path0_ids) else \
            pd.DataFrame(columns=["r_multiple", "side", "net_pnl",
                                  "decision_time"])
        s0 = summarize_trades(path0_trades)
        from2021 = path0_trades[pd.to_datetime(
            path0_trades["decision_time"]) >= "2021-01-01"] \
            if len(path0_trades) else path0_trades
        s21 = summarize_trades(from2021)
        shorts0 = path0_trades[path0_trades["side"] == -1] \
            if len(path0_trades) else path0_trades
        longs0 = path0_trades[path0_trades["side"] == 1] \
            if len(path0_trades) else path0_trades
        ss, sl = summarize_trades(shorts0), summarize_trades(longs0)
        shorts21 = shorts0[pd.to_datetime(shorts0["decision_time"])
                           >= "2021-01-01"] if len(shorts0) else shorts0
        ss21 = summarize_trades(shorts21)
        exps = pooled["path_expectancy_r"]
        paired = int(sum(1 for e, c in zip(exps, champ_paths)
                         if e is not None and e >= c))
        max_share = float(path0_trades["r_multiple"].max() / s0["total_r"]) \
            if len(path0_trades) and s0["total_r"] > 0 else None
        n_short_passed_path0 = int(sum(
            int((cand["side"].iloc[passed_per_split[i]] == -1).sum())
            for i in path0_ids))
        m = {
            "variant": variant,
            "median_expectancy_r": pooled["median_expectancy_r"],
            "mean_expectancy_r": float(np.mean(
                [e for e in exps if e is not None])),
            "paths_positive": pooled["paths_positive"],
            "paired_paths_ge_champion": paired,
            "path_expectancy_r": exps,
            "path_n_trades": pooled["path_n_trades"],
            "path0_n_trades": s0["n_trades"],
            "path0_total_r": s0["total_r"],
            "path0_expectancy_r": s0["expectancy_r"],
            "path0_from2021_expectancy_r": s21["expectancy_r"],
            "path0_from2021_n": s21["n_trades"],
            "turnover_per_month": s0["n_trades"] / dev_months,
            "max_trade_share_of_total_r": max_share,
            "short_path0_passed": n_short_passed_path0,
            "short_path0_n": ss["n_trades"],
            "short_path0_expectancy_r_full_units": ss["expectancy_r"],
            "short_path0_expectancy_r_per_unit": (
                ss["expectancy_r"] / variant["short_size_frac"]
                if ss["expectancy_r"] is not None else None),
            "short_path0_total_r": ss["total_r"],
            "short_path0_from2021_expectancy_r": ss21["expectancy_r"],
            "short_path0_from2021_n": ss21["n_trades"],
            "long_path0_n": sl["n_trades"],
            "long_path0_expectancy_r": sl["expectancy_r"],
            "long_path0_total_r": sl["total_r"],
        }
        tid = record(desc, {"batch": "challenger1-shorts-addon",
                            "variant": variant, "rule": asdict(
                                rule.RuleParams()),
                            "fee": cfg.fee, "long_coverage": 0.12,
                            "dev": [str(feats.index.min()),
                                    str(feats.index.max())],
                            "lockbox_start": str(lockbox_start),
                            "sub_runs": 66, "purge": 20, "embargo": 28},
                     {k: m[k] for k in (
                         "median_expectancy_r", "mean_expectancy_r",
                         "paths_positive", "paired_paths_ge_champion",
                         "path_expectancy_r", "path0_n_trades",
                         "path0_total_r", "path0_expectancy_r",
                         "path0_from2021_expectancy_r",
                         "turnover_per_month", "short_path0_n",
                         "short_path0_expectancy_r_full_units",
                         "short_path0_total_r",
                         "short_path0_from2021_expectancy_r")})
        m["trial_id"] = tid
        m["description"] = desc
        results["variants"][key] = m
        save()
        print(f"{key}: median={m['median_expectancy_r']:.4f} "
              f"paired={paired}/11 path0 n={s0['n_trades']} "
              f"totR={s0['total_r']:.2f} shorts n={ss['n_trades']} "
              f"exp={ss['expectancy_r']} 2021+short={ss21['expectancy_r']} "
              f"trial={tid}", flush=True)

    # nulls for variants beating champion median
    tt0 = [tt[i] for i in path0_ids]
    for key, variant in VARIANTS.items():
        m = results["variants"][key]
        if m["median_expectancy_r"] is None or \
                m["median_expectancy_r"] <= champ_median:
            m["null_p"] = None
            m["null_note"] = "not run: median did not beat champion"
            continue
        if m.get("null_p") is not None:
            continue
        tasks = []
        for draw in range(N_NULL):
            for si, (tr, te) in enumerate(tt0):
                y_shuf = meta.shuffled_labels(
                    cand["y"].to_numpy(int)[tr], seed=draw * 100 + si)
                tasks.append((tr, te, y_shuf))
        # shuffled fits identical across variants AND identical to
        # challenger1 base/binary/X_base null fits (same pool, path-0
        # splits, shuffle seeds); shared disk checkpoint, chunked
        if "fits_null" not in G:
            ckpt = ROOT / "data" / "book6" / \
                "null_cache_base_binary_X_base.json"
            fits = []
            if ckpt.exists():
                for f in json.loads(ckpt.read_text()):
                    fits.append({
                        "score": np.array(f["score"], float),
                        "oof": np.array([np.nan if v is None else v
                                         for v in f["oof"]], float),
                        "p_break": f["p_break"]})
                print(f"shorts null: resumed {len(fits)}/{len(tasks)} "
                      "checkpointed fits", flush=True)
            while len(fits) < len(tasks):
                chunk = tasks[len(fits):len(fits) + 60]
                fits.extend(pool.map(_fit_task, chunk))
                ckpt.write_text(json.dumps([{
                    "score": f["score"].tolist(),
                    "oof": [None if np.isnan(v) else float(v)
                            for v in f["oof"]],
                    "p_break": f["p_break"]} for f in fits]))
                print(f"shorts null: {len(fits)}/{len(tasks)} fits",
                      flush=True)
            G["fits_null"] = fits
        fits_null = G["fits_null"]
        bt_tasks = []
        for draw in range(N_NULL):
            for si, (tr, te) in enumerate(tt0):
                fit = fits_null[draw * len(tt0) + si]
                bt_tasks.append((passed_for(fit, te, variant), variant))
        split_null = pool.map(_bt_task, bt_tasks)
        null_exp, null_tot = [], []
        for draw in range(N_NULL):
            frames = [split_null[draw * len(tt0) + si]
                      for si in range(len(tt0))]
            frames = [t for t in frames if len(t)]
            pooled_t = pd.concat(frames) if frames else \
                pd.DataFrame(columns=["r_multiple"])
            null_exp.append(summarize_trades(pooled_t)["expectancy_r"]
                            if len(pooled_t) else np.nan)
            null_tot.append(float(pooled_t["r_multiple"].sum())
                            if len(pooled_t) else 0.0)
        null_exp, null_tot = np.array(null_exp), np.array(null_tot)
        obs = m["path0_expectancy_r"]
        p_exp = float((1 + int(np.nansum(null_exp >= obs))) / (N_NULL + 1))
        desc = f"challenger1 shorts add-on shuffled-label null 100x path0 {key}"
        tid = record(desc, {"batch": "challenger1-shorts-addon",
                            "variant": variant, "sub_runs": N_NULL,
                            "path": 0, "lockbox_start": str(lockbox_start)},
                     {"p_value_expectancy": p_exp,
                      "expectancy_r_mean": float(np.nanmean(null_exp)),
                      "observed_path0_expectancy_r": obs})
        m["null_p"] = p_exp
        m["null_expectancy_mean"] = float(np.nanmean(null_exp))
        m["null_trial_id"] = tid
        save()
        print(f"null {key}: p={p_exp:.3f} trial={tid}", flush=True)

    for m in results["variants"].values():
        m.setdefault("null_p", None)
        m["crown"] = crown_eligible(m, champ_median)
        m["net_positive_design"] = bool(
            m["median_expectancy_r"] is not None
            and m["median_expectancy_r"] > champ_median
            and (m["short_path0_expectancy_r_full_units"] or -9) > 0
            and (m["short_path0_from2021_expectancy_r"] or -9) > 0)
    results["ledger_trials_total"] = ledger.count()
    save()
    pool.close(); pool.join()
    print(json.dumps({k: {"median": v["median_expectancy_r"],
                          "short_exp": v["short_path0_expectancy_r_full_units"],
                          "short_n": v["short_path0_n"],
                          "null_p": v.get("null_p"),
                          "eligible": v["crown"]["eligible"],
                          "net_positive": v["net_positive_design"]}
                      for k, v in results["variants"].items()}, indent=1))
    print("ledger", ledger.count(), "/150")
    return results


if __name__ == "__main__":
    main()

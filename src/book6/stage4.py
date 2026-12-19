"""Book #6 stage 4: meta-labeler (candidate A + ML gate).

PRE-DECLARED 2026-12-18 BEFORE any stage-4 evaluation (design v2.1;
stage-3 baseline: A alone +0.111R/trade, fails G1 PBO/DSR, shorts
-0.147R, 2021+ negative):

Primary: A+meta. Also run: A+meta-longonly (the pre-declared
shorts-OFF design rule as its own trial — shorts validation
expectancy was <= 0 in stage 3), A-longonly rule, ridge-only and
ET-only ablations. Candidates B/B2/C/D are NOT run this stage: the
task prioritizes A+meta + shorts-off + placebo, and B/C/D have only
one-line definitions in the design (no pre-declared primary/label/
timing spec) — inventing those definitions after seeing stage-3
results would be unregistered design. They need their own
pre-declaration before any trial.

Meta spec: see book6.meta docstring (ridge+ExtraTrees 5-seed bag,
Platt on purged inner OOF, uniqueness weights, label = simulated
exit-policy net outcome via candidate_trade, features 25+2 gated +
missing indicator, gate q > max(p_break+4pp, 88th pct of inner-OOF
q) = pre-declared 12% coverage). GBM joins only if inner-OOF
log-loss improves >= 0.002, checked on train-only folds of CPCV
path-0 splits BEFORE outer evaluation.

Evaluation (every batch a trial-ledger entry; dev only, lockbox
sliced off before computation and never read):
 1. candidate labels (758 candidates, simulated individually)
 2. GBM inclusion check (train-only inner OOF)
 3. CPCV nested: 66 splits, meta trained ONLY on each split's train
    candidates (purge/embargo + label-overlap drop), 11 paths;
    A+meta and A+meta-longonly from the same predictions
 4. A-longonly full-dev (shorts-off rule trial)
 5. CSCV PBO over PRE-DECLARED distinct-systems set {A, A-longonly,
    A+meta, A+meta-longonly, A+meta-ridge, A+meta-ET} x 12 groups
    (meta refit excluding each group) — replaces stage-3's
    parameter-neighbor set, as stage 3 said stage 4 should
 6. expanding WF quarterly 2020Q1+, refit per fold
 7. cost stress 0.20/0.30%/side on path-0 assembly
 8. plateau: coverage/margin +/-20% on path-0 assembly
 9. shuffled-label null 100x (path-0 assembly, full refit per draw)
10. random-gate placebo 100x (same pass count, random candidates)
G1 (primary = A+meta): median path expectancy > 0, >= 8/11 paths
positive, PBO <= 0.20, DSR >= 0.95. DSR pre-declared inputs:
per-trade Sharpe of path-0 pooled trades, n = path-0 trades,
n_trials = final ledger count, sr_var across the 6 PBO configs'
per-trade Sharpes. A+meta-longonly G1 legs reported secondarily;
picking it after seeing both is selection and will be labeled so.
Path 0 is pre-declared for diagnostics/null/placebo/DSR (not chosen
from results). If A+meta fails G1, the abandon-rule discussion for
Kass triggers — reported plainly, not forced.

Run: PYTHONPATH=src .venv/bin/python -m book6.stage4
Writes data/book6/stage4_results.json. No production code touched.
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from book6 import backtester as bt
from book6 import cpcv, data as bd, features as bf, meta, rule
from book6.config import DESIGN_START, FEATURES_CORE, FEATURES_GATED, Book6Config
from book6.stage3 import cscv_pbo, pool_paths, summarize_trades, year_by_year

ROOT = Path(__file__).resolve().parents[2]
LEDGER_PATH = ROOT / "data" / "book6" / "trial_ledger.json"
RESULTS_PATH = ROOT / "data" / "book6" / "stage4_results.json"
WARMUP_START = "2017-01-01"
LABEL_HORIZON_DAYS = 60
N_NULL = 100
N_PLACEBO = 100

# fork-shared globals for workers
G: dict = {}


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
                      "exit_reason": out["exit_reason"],
                      "hold_hours": float(out["hold_hours"]),
                      "truncated": bool(out["exit_reason"] == "end")}


def _bt_task(task):
    side_arr, fee, allow_shorts = task
    side_arr = np.asarray(side_arr, int)
    cfg = replace(G["cfg"], fee=fee, allow_shorts=allow_shorts)
    nz = np.where(side_arr != 0)[0]
    # Segment-sliced fast path: R multiples are scale-invariant in
    # equity, and a flat start + 60d tail buffer reproduces the
    # full-bar masked run exactly (verified: A PBO row vs stage 3).
    # Any open position at slice end falls back to the full run.
    if len(nz) and nz[-1] - nz[0] < 0.6 * len(side_arr):
        t0 = G["feats"].index[nz[0]]
        t1 = G["feats"].index[nz[-1]] + pd.Timedelta(days=60)
        bars = G["dev_bars"][(G["dev_bars"].index >= t0)
                             & (G["dev_bars"].index < t1)]
        dec = pd.DataFrame({"side": side_arr[nz[0]:nz[-1] + 1]},
                           index=G["feats"].index[nz[0]:nz[-1] + 1])
        aux = G["aux"].loc[dec.index]
        res = bt.run_backtest(bars, dec, cfg, aux=aux)
        if res.open_position is None:
            return res.trades
    dec = pd.DataFrame({"side": side_arr}, index=G["feats"].index)
    res = bt.run_backtest(G["dev_bars"], dec, cfg, aux=G["aux"])
    return res.trades


def _fit_task(task):
    """Fit gate on train candidate rows, predict test candidate rows.
    task: (train_cand_idx, test_cand_idx, models, y_override or None)"""
    tr, te, models, y_over = task
    cand = G["cand"]
    y = cand["y"].to_numpy(int)[tr] if y_over is None else np.asarray(y_over)
    gate = meta.fit_gate(G["X"][tr], y, cand["r"].to_numpy(float)[tr],
                         cand["time"].iloc[tr], cand["exit_time"].iloc[tr],
                         models=models)
    q = meta.predict_gate(gate, G["X"][te]) if len(te) else np.array([])
    return {"q": q, "threshold": gate["threshold"],
            "p_break": gate["p_break"], "q_quantile": gate["q_quantile"],
            "oof_auc": gate["oof_auc"],
            "oof_logloss_raw": gate["oof_logloss_raw"],
            "oof_cal": gate["oof_cal"], "n_train": gate["n_train"]}


def _null_task(seed: int):
    """One shuffled-label draw: refit on path-0 splits, assemble sides."""
    cand, splits = G["cand"], G["path0_splits"]
    side = np.zeros(len(G["feats"]), int)
    for si, (tr, te) in enumerate(splits):
        y_shuf = meta.shuffled_labels(cand["y"].to_numpy(int)[tr],
                                      seed=seed * 100 + si)
        out = _fit_task((tr, te, G["models"], y_shuf))
        passed = te[meta.apply_gate(out["q"], out["threshold"])]
        side[cand["pos"].to_numpy(int)[passed]] = \
            cand["side"].to_numpy(int)[passed]
    return side


# ------------------------------------------------------------------ helpers
def _train_candidates(cand, allowed_positions, test_intervals):
    """Candidate row indices usable for training: decision position in
    allowed set, label not truncated, label span doesn't cross a test
    interval start."""
    allowed = set(np.asarray(allowed_positions, int).tolist())
    mask = np.array([p in allowed for p in cand["pos"]]) \
        & ~cand["truncated"].to_numpy(bool)
    if test_intervals:
        mask &= meta.drop_label_overlap(cand["time"], cand["exit_time"],
                                        test_intervals)
    return np.where(mask)[0]


def _test_candidates(cand, positions):
    pos_set = set(np.asarray(positions, int).tolist())
    return np.where(np.array([p in pos_set for p in cand["pos"]]))[0]


def _signals_from_pass(cand, passed_cand_idx, n_decisions, longonly=False):
    side = np.zeros(n_decisions, int)
    for ci in passed_cand_idx:
        s = int(cand["side"].iloc[ci])
        if longonly and s < 0:
            continue
        side[int(cand["pos"].iloc[ci])] = s
    return side


def _masked_rule_signals(signals, keep_positions, longonly=False):
    side = signals["side"].to_numpy(int).copy()
    mask = np.zeros(len(side), bool)
    mask[np.asarray(list(keep_positions), int)] = True
    side[~mask] = 0
    if longonly:
        side[side < 0] = 0
    return side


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
    signals = rule.trend_signals(feats)
    n = len(feats)
    cand_pos = np.where(signals["side"].to_numpy() != 0)[0]
    assert int((signals["side"] == 1).sum()) == 460
    assert int((signals["side"] == -1).sum()) == 298
    X = feats[list(FEATURES_CORE) + list(FEATURES_GATED)].to_numpy(float)
    X = np.column_stack([X[cand_pos],
                         np.isnan(feats["dvol_z"].to_numpy(float)[cand_pos])
                         .astype(float)])
    G.update(feats=feats, dev_bars=dev_bars, aux=aux, cfg=cfg,
             signals=signals, lockbox_start=lockbox_start, X=X)
    ledger = cpcv.TrialLedger(LEDGER_PATH)
    _recorded = {e["description"] for e in ledger.entries()}
    _orig_record = ledger.record
    def _record_once(desc, config, metrics=None):
        # crash-rerun guard: identical batch already recorded (and its
        # result never seen/selected on) is not double-counted
        if desc in _recorded:
            print("ledger skip (already recorded):", desc, flush=True)
            return -1
        _recorded.add(desc)
        return _orig_record(desc, config, metrics)
    ledger.record = _record_once
    base_config = {"rule": asdict(rule.RuleParams()), "fee": cfg.fee,
                   "dev": [str(feats.index.min()), str(feats.index.max())],
                   "lockbox_start": str(lockbox_start),
                   "meta": {"models_base": ["ridge", "et"], "seeds": 5,
                            "coverage": meta.COVERAGE,
                            "margin": meta.MARGIN,
                            "features": "25 core + 2 gated + dvol_missing",
                            "calibration": "platt on purged inner OOF"}}
    results: dict = {"base_config": base_config,
                     "predeclared": {
                         "primary": "A+meta",
                         "pbo_configs": ["A", "A_longonly", "A_meta",
                                         "A_meta_longonly", "A_meta_ridge",
                                         "A_meta_et"],
                         "dsr_path": 0, "null_path": 0,
                         "b_c_d_not_run": "prioritized A+meta; B/C/D lack "
                                          "pre-declared definitions"}}
    pool = mp.get_context("fork").Pool(4)

    # 1. candidate labels
    label_out = dict(pool.map(_label_task, cand_pos.tolist()))
    rows = []
    for ci, pos in enumerate(cand_pos):
        lab = label_out[pos]
        rows.append({"pos": int(pos), "time": feats.index[pos],
                     "side": int(signals["side"].iloc[pos]),
                     "y": lab["y"] if lab else None,
                     "r": lab["r"] if lab else None,
                     "exit_time": pd.Timestamp(lab["exit_time"])
                     if lab else pd.NaT,
                     "exit_reason": lab["exit_reason"] if lab else None,
                     "hold_hours": lab["hold_hours"] if lab else None,
                     "truncated": lab["truncated"] if lab else True})
    cand = pd.DataFrame(rows)
    G["cand"] = cand
    pool.close(); pool.join()          # refork so workers see G["cand"]
    pool = mp.get_context("fork").Pool(4)
    lab_stats = {"n_candidates": int(len(cand)),
                 "n_long": int((cand["side"] == 1).sum()),
                 "n_short": int((cand["side"] == -1).sum()),
                 "n_truncated_excluded_from_training":
                     int(cand["truncated"].sum()),
                 "candidate_win_rate": float(cand.loc[~cand["truncated"],
                                                      "y"].mean()),
                 "candidate_mean_r": float(cand.loc[~cand["truncated"],
                                                    "r"].mean()),
                 "long_win_rate": float(cand.loc[(cand["side"] == 1)
                                                 & ~cand["truncated"],
                                                 "y"].mean()),
                 "short_win_rate": float(cand.loc[(cand["side"] == -1)
                                                  & ~cand["truncated"],
                                                  "y"].mean())}
    results["labels"] = lab_stats
    ledger.record("stage4 candidate labels via candidate_trade (758)",
                  {**base_config, "label_horizon_days": LABEL_HORIZON_DAYS},
                  lab_stats)
    print("labels done", lab_stats, flush=True)

    splits = cpcv.cpcv_splits(n)
    groups = cpcv.make_groups(n, 12)
    group_intervals = [(feats.index[g[0]], feats.index[g[-1]])
                       for g in groups]
    paths_idx = cpcv.cpcv_paths()
    path0_split_ids = paths_idx[0]

    def split_train_test(s):
        intervals = [group_intervals[g] for g in s.test_groups]
        tr = _train_candidates(cand, s.train_idx, intervals)
        te = _test_candidates(cand, s.test_idx)
        return tr, te

    # 2. GBM inclusion check (train-only inner OOF, path-0 splits)
    gbm_tasks, base_tasks = [], []
    for si in path0_split_ids:
        tr, te = split_train_test(splits[si])
        base_tasks.append((tr, te, ("ridge", "et"), None))
        gbm_tasks.append((tr, te, ("ridge", "et", "gbm"), None))
    base_fits = pool.map(_fit_task, base_tasks)
    gbm_fits = pool.map(_fit_task, gbm_tasks)

    def pooled_ll(fits):
        return float(np.average([f["oof_logloss_raw"] for f in fits],
                                weights=[f["n_train"] for f in fits]))
    ll_base, ll_gbm = pooled_ll(base_fits), pooled_ll(gbm_fits)
    use_gbm = (ll_base - ll_gbm) >= 0.002
    models = ("ridge", "et", "gbm") if use_gbm else ("ridge", "et")
    G["models"] = models
    results["gbm_check"] = {"oof_logloss_ridge_et": ll_base,
                            "oof_logloss_with_gbm": ll_gbm,
                            "improvement": ll_base - ll_gbm,
                            "gbm_included": bool(use_gbm),
                            "models_used": list(models)}
    ledger.record("stage4 GBM inclusion check v3 weight-fix (inner OOF log-loss)",
                  {**base_config, "sub_runs": 12,
                   "rule": "include GBM iff improvement >= 0.002"},
                  results["gbm_check"])
    print("gbm check", results["gbm_check"], flush=True)

    # 3. CPCV nested A+meta (+ longonly from same predictions)
    split_tt = [split_train_test(s) for s in splits]
    G["path0_splits"] = [split_tt[si] for si in path0_split_ids]
    fits = pool.map(_fit_task,
                    [(tr, te, models, None) for tr, te in split_tt])
    bt_tasks, bt_tasks_lo = [], []
    split_pass = []
    for (tr, te), fit in zip(split_tt, fits):
        passed = te[meta.apply_gate(fit["q"], fit["threshold"])]
        split_pass.append(passed)
        bt_tasks.append((_signals_from_pass(cand, passed, n), cfg.fee, True))
        bt_tasks_lo.append((_signals_from_pass(cand, passed, n,
                                               longonly=True),
                            cfg.fee, False))
    split_trades = pool.map(_bt_task, bt_tasks)
    split_trades_lo = pool.map(_bt_task, bt_tasks_lo)
    pooled = pool_paths([[split_trades[i] for i in p] for p in paths_idx])
    pooled_lo = pool_paths([[split_trades_lo[i] for i in p]
                            for p in paths_idx])
    # pooled OOS prediction quality (each candidate seen in 11 splits)
    q_all, y_all = [], []
    for (tr, te), fit in zip(split_tt, fits):
        ok = ~cand["truncated"].to_numpy(bool)[te]
        q_all.extend(fit["q"][ok].tolist())
        y_all.extend(cand["y"].to_numpy(int)[te][ok].tolist())
    q_all, y_all = np.array(q_all), np.array(y_all)
    bins = []
    for lo in np.arange(0, 1, 0.1):
        m = (q_all >= lo) & (q_all < lo + 0.1)
        if m.sum() >= 20:
            bins.append({"bin": [round(float(lo), 1), round(float(lo + .1), 1)],
                         "n": int(m.sum()), "mean_q": float(q_all[m].mean()),
                         "win_rate": float(y_all[m].mean())})
    pass_counts = [len(p) for p in split_pass]
    test_counts = [len(te) for _, te in split_tt]
    results["cpcv_meta"] = {
        **pooled,
        "oos_auc": float(roc_auc_score(y_all, q_all)),
        "oos_logloss": float(log_loss(y_all, np.clip(q_all, 1e-6, 1 - 1e-6))),
        "oos_brier": float(np.mean((q_all - y_all) ** 2)),
        "base_rate": float(y_all.mean()),
        "calibration_bins": bins,
        "pass_rate_of_candidates": float(np.sum(pass_counts)
                                         / np.sum(test_counts)),
        "threshold_median": float(np.median([f["threshold"] for f in fits])),
        "p_break_median": float(np.median([f["p_break"] for f in fits])),
        "inner_oof_auc_median": float(np.median([f["oof_auc"]
                                                 for f in fits]))}
    results["cpcv_meta_longonly"] = pooled_lo
    ledger.record("stage4 CPCV nested A+meta v3 weight-fix 66 splits 11 paths",
                  {**base_config, "models": list(models), "sub_runs": 66,
                   "purge": 20, "embargo": 28},
                  {"median_expectancy_r": pooled["median_expectancy_r"],
                   "paths_positive": pooled["paths_positive"],
                   "path_expectancy_r": pooled["path_expectancy_r"],
                   "oos_auc": results["cpcv_meta"]["oos_auc"],
                   "pass_rate": results["cpcv_meta"]
                   ["pass_rate_of_candidates"]})
    ledger.record("stage4 CPCV A+meta-longonly v3 weight-fix (shorts-off trial)",
                  {**base_config, "models": list(models), "sub_runs": 66,
                   "shorts": "off (pre-declared rule, stage3 shorts -0.147R)"},
                  {"median_expectancy_r": pooled_lo["median_expectancy_r"],
                   "paths_positive": pooled_lo["paths_positive"],
                   "path_expectancy_r": pooled_lo["path_expectancy_r"]})
    print("cpcv meta", pooled["median_expectancy_r"],
          pooled["paths_positive"], "longonly",
          pooled_lo["median_expectancy_r"], pooled_lo["paths_positive"],
          flush=True)

    # path-0 assembly (pre-declared diagnostics path)
    path0_pass = np.concatenate([split_pass[si] for si in path0_split_ids])
    path0_side = _signals_from_pass(cand, path0_pass, n)
    path0_trades = pd.concat([split_trades[si] for si in path0_split_ids]) \
        if any(len(split_trades[si]) for si in path0_split_ids) \
        else pd.DataFrame(columns=["r_multiple", "side", "net_pnl",
                                   "decision_time"])
    path0_summary = summarize_trades(path0_trades)
    results["path0"] = {**path0_summary,
                        "n_passed_candidates": int(len(path0_pass)),
                        "pass_long": int((cand["side"].iloc[path0_pass]
                                          == 1).sum()),
                        "pass_short": int((cand["side"].iloc[path0_pass]
                                           == -1).sum()),
                        "year_by_year": year_by_year(path0_trades),
                        "pre2021": summarize_trades(path0_trades[
                            pd.to_datetime(path0_trades["decision_time"])
                            < "2021-01-01"]) if len(path0_trades) else None,
                        "from2021": summarize_trades(path0_trades[
                            pd.to_datetime(path0_trades["decision_time"])
                            >= "2021-01-01"]) if len(path0_trades) else None}

    # 4. A-longonly full-dev
    lo_trades = pool.map(_bt_task, [(_masked_rule_signals(
        signals, range(n), longonly=True), cfg.fee, False)])[0]
    lo_summary = summarize_trades(lo_trades)
    results["a_longonly_fulldev"] = lo_summary
    ledger.record("stage4 A-longonly rule full-dev (shorts-off)",
                  {**base_config, "shorts": "off"},
                  {k: lo_summary[k] for k in ("n_trades", "expectancy_r",
                                              "total_r")})
    print("a longonly", lo_summary, flush=True)

    # 5. PBO distinct systems x 12 groups
    pbo_fit_tasks, pbo_meta = [], []
    for gi, g in enumerate(groups):
        banned = set(range(max(0, g[0] - 20), min(n, g[-1] + 1 + 28)))
        allowed = np.array([i for i in range(n) if i not in banned])
        tr = _train_candidates(cand, allowed, [group_intervals[gi]])
        te = _test_candidates(cand, g)
        pbo_meta.append((tr, te))
        for variant in (models, ("ridge",), ("et",)):
            pbo_fit_tasks.append((tr, te, variant, None))
    pbo_fits = pool.map(_fit_task, pbo_fit_tasks)
    config_names = results["predeclared"]["pbo_configs"]
    bt_by_config: dict[str, list] = {c: [] for c in config_names}
    for gi, g in enumerate(groups):
        tr, te = pbo_meta[gi]
        fit_full, fit_ridge, fit_et = pbo_fits[gi * 3:(gi + 1) * 3]
        passed = {name: te[meta.apply_gate(f["q"], f["threshold"])]
                  for name, f in (("A_meta", fit_full),
                                  ("A_meta_ridge", fit_ridge),
                                  ("A_meta_et", fit_et))}
        bt_by_config["A"].append((_masked_rule_signals(signals, g),
                                  cfg.fee, True))
        bt_by_config["A_longonly"].append(
            (_masked_rule_signals(signals, g, longonly=True), cfg.fee, False))
        bt_by_config["A_meta"].append(
            (_signals_from_pass(cand, passed["A_meta"], n), cfg.fee, True))
        bt_by_config["A_meta_longonly"].append(
            (_signals_from_pass(cand, passed["A_meta"], n, longonly=True),
             cfg.fee, False))
        bt_by_config["A_meta_ridge"].append(
            (_signals_from_pass(cand, passed["A_meta_ridge"], n),
             cfg.fee, True))
        bt_by_config["A_meta_et"].append(
            (_signals_from_pass(cand, passed["A_meta_et"], n), cfg.fee, True))
    matrix, config_summaries, config_sr = [], {}, {}
    for name in config_names:
        trades_g = pool.map(_bt_task, bt_by_config[name])
        matrix.append([float(t["r_multiple"].sum()) if len(t) else 0.0
                       for t in trades_g])
        pooled_g = pd.concat([t for t in trades_g if len(t)]) \
            if any(len(t) for t in trades_g) else pd.DataFrame(
                columns=["r_multiple", "side", "net_pnl"])
        config_summaries[name] = summarize_trades(pooled_g)
        r = pooled_g["r_multiple"].to_numpy(float) if len(pooled_g) else \
            np.array([])
        config_sr[name] = float(r.mean() / r.std(ddof=1)) \
            if len(r) > 1 and r.std(ddof=1) > 0 else 0.0
    pbo = cscv_pbo(np.array(matrix))
    results["pbo"] = {**pbo, "configs": config_names,
                      "group_total_r_matrix": matrix,
                      "config_pooled_group_summaries": config_summaries,
                      "config_sr_per_trade": config_sr}
    ledger.record("stage4 CSCV PBO distinct systems x 12 groups",
                  {**base_config, "models": list(models), "sub_runs": 72,
                   "configs": config_names},
                  {"pbo": pbo["pbo"]})
    print("pbo", pbo["pbo"], config_summaries, flush=True)

    # 6. expanding WF quarterly 2020Q1+
    folds, wf_tasks = [], []
    q = pd.Timestamp("2020-01-01")
    while q < lockbox_start:
        q_end = min(q + pd.DateOffset(months=3), lockbox_start)
        keep_pos = np.where((feats.index >= q) & (feats.index < q_end))[0]
        allowed = np.where(feats.index < q - pd.Timedelta(days=5))[0]
        tr = _train_candidates(cand, allowed, [(q, q_end)])
        te = _test_candidates(cand, keep_pos)
        folds.append((q, q_end, keep_pos, tr, te))
        wf_tasks.append((tr, te, models, None))
        q = q + pd.DateOffset(months=3)
    wf_fits = pool.map(_fit_task, wf_tasks)
    wf_bt = []
    for (q0, q1, keep_pos, tr, te), fit in zip(folds, wf_fits):
        passed = te[meta.apply_gate(fit["q"], fit["threshold"])]
        wf_bt.append((_signals_from_pass(cand, passed, n), cfg.fee, True))
    wf_trades_g = pool.map(_bt_task, wf_bt)
    wf_rows = [{"fold": f"{q0.year}Q{q0.quarter}",
                "test": [str(q0.date()), str(q1.date())],
                "n_train_candidates": int(len(tr)),
                **summarize_trades(t)}
               for (q0, q1, _, tr, _), t in zip(folds, wf_trades_g)]
    wf_pooled_trades = pd.concat([t for t in wf_trades_g if len(t)]) \
        if any(len(t) for t in wf_trades_g) else pd.DataFrame(
            columns=["r_multiple", "side", "net_pnl", "decision_time"])
    wf_summary = summarize_trades(wf_pooled_trades)
    results["walk_forward_meta"] = {
        "folds": wf_rows, "n_folds": len(wf_rows),
        "folds_positive": int(sum(1 for f in wf_rows
                                  if (f["expectancy_r"] or 0) > 0)),
        "pooled": wf_summary,
        "year_by_year": year_by_year(wf_pooled_trades)}
    ledger.record("stage4 expanding WF quarterly A+meta refit",
                  {**base_config, "models": list(models),
                   "sub_runs": len(wf_rows)},
                  {"pooled_expectancy_r": wf_summary["expectancy_r"],
                   "pooled_n_trades": wf_summary["n_trades"],
                   "folds_positive": results["walk_forward_meta"]
                   ["folds_positive"]})
    print("wf", wf_summary, flush=True)

    # 7. cost stress on path-0 assembly
    stress = {}
    for fee in (0.002, 0.003):
        t = pool.map(_bt_task, [(path0_side, fee, True)])[0]
        stress[str(fee)] = summarize_trades(t)
        ledger.record(f"stage4 A+meta path0 cost stress fee={fee}/side",
                      {**base_config, "fee": fee, "path": 0},
                      {k: stress[str(fee)][k] for k in
                       ("n_trades", "expectancy_r", "total_r")})
    results["cost_stress_path0"] = stress
    print("cost", stress, flush=True)

    # 8. plateau coverage/margin +-20% on path-0
    plateau = {}
    variants = {"coverage-20%": (meta.COVERAGE * 0.8, meta.MARGIN),
                "coverage+20%": (meta.COVERAGE * 1.2, meta.MARGIN),
                "margin-20%": (meta.COVERAGE, meta.MARGIN * 0.8),
                "margin+20%": (meta.COVERAGE, meta.MARGIN * 1.2)}
    plat_tasks = []
    for name, (cov, marg) in variants.items():
        passed_all = []
        for si in path0_split_ids:
            tr, te = split_tt[si]
            fit = fits[si]
            qq = meta.coverage_quantile(
                fit["oof_cal"][~np.isnan(fit["oof_cal"])], cov)
            thr = meta.gate_threshold(fit["p_break"], marg, qq)
            passed_all.append(te[meta.apply_gate(fit["q"], thr)])
        passed_all = np.concatenate(passed_all) if passed_all else \
            np.array([], int)
        plat_tasks.append((_signals_from_pass(cand, passed_all, n),
                           cfg.fee, True))
    for name, t in zip(variants, pool.map(_bt_task, plat_tasks)):
        plateau[name] = summarize_trades(t)
    base_exp = path0_summary["expectancy_r"]
    if base_exp is not None and base_exp > 0:
        score = float(np.mean([(plateau[k]["expectancy_r"] or -9)
                               >= 0.5 * base_exp for k in plateau]))
    else:
        score = float(np.mean([(plateau[k]["expectancy_r"] or -9)
                               >= (base_exp or 0) for k in plateau]))
    results["plateau_path0"] = {"neighbors": plateau,
                                "plateau_score": score,
                                "base_expectancy_r": base_exp}
    ledger.record("stage4 A+meta plateau coverage/margin +-20% path0",
                  {**base_config, "sub_runs": 4, "path": 0},
                  {"plateau_score": score,
                   **{k: v["expectancy_r"] for k, v in plateau.items()}})
    print("plateau", plateau, score, flush=True)

    # 9. shuffled-label null 100x
    pool.close(); pool.join()          # refork so workers see models/path0
    pool = mp.get_context("fork").Pool(4)
    null_sides = pool.map(_null_task, range(N_NULL))
    null_trades = pool.map(_bt_task,
                           [(s, cfg.fee, True) for s in null_sides])
    null_exp = np.array([summarize_trades(t)["expectancy_r"]
                         if len(t) else np.nan for t in null_trades])
    null_tot = np.array([float(t["r_multiple"].sum()) if len(t) else 0.0
                         for t in null_trades])
    null_n = np.array([len(t) for t in null_trades])
    obs_exp, obs_tot = base_exp, path0_summary["total_r"]
    results["shuffled_label_null"] = {
        "n_draws": N_NULL,
        "expectancy_r_mean": float(np.nanmean(null_exp)),
        "expectancy_r_p95": float(np.nanpercentile(null_exp, 95)),
        "total_r_mean": float(null_tot.mean()),
        "n_trades_median": float(np.median(null_n)),
        "observed_expectancy_r": obs_exp, "observed_total_r": obs_tot,
        "p_value_expectancy": float(
            (1 + int(np.nansum(null_exp >= obs_exp))) / (N_NULL + 1))
        if obs_exp is not None else None,
        "p_value_total_r": float(
            (1 + int((null_tot >= obs_tot).sum())) / (N_NULL + 1))}
    ledger.record("stage4 shuffled-label null 100x path0",
                  {**base_config, "models": list(models),
                   "sub_runs": N_NULL, "path": 0},
                  {k: results["shuffled_label_null"][k] for k in
                   ("p_value_expectancy", "p_value_total_r",
                    "expectancy_r_mean")})
    print("null", results["shuffled_label_null"], flush=True)

    # 10. random-gate placebo 100x (same pass count)
    rng = np.random.default_rng(42)
    placebo_tasks = []
    for _ in range(N_PLACEBO):
        passed = rng.choice(len(cand), size=len(path0_pass), replace=False)
        placebo_tasks.append((_signals_from_pass(cand, passed, n),
                              cfg.fee, True))
    placebo_trades = pool.map(_bt_task, placebo_tasks)
    pl_exp = np.array([summarize_trades(t)["expectancy_r"]
                       if len(t) else np.nan for t in placebo_trades])
    pl_tot = np.array([float(t["r_multiple"].sum()) if len(t) else 0.0
                       for t in placebo_trades])
    results["random_gate_placebo"] = {
        "n_draws": N_PLACEBO, "pass_count": int(len(path0_pass)),
        "expectancy_r_mean": float(np.nanmean(pl_exp)),
        "expectancy_r_p95": float(np.nanpercentile(pl_exp, 95)),
        "p_value_expectancy": float(
            (1 + int(np.nansum(pl_exp >= obs_exp))) / (N_PLACEBO + 1))
        if obs_exp is not None else None,
        "p_value_total_r": float(
            (1 + int((pl_tot >= obs_tot).sum())) / (N_PLACEBO + 1))}
    ledger.record("stage4 random-gate placebo 100x path0",
                  {**base_config, "sub_runs": N_PLACEBO, "path": 0,
                   "pass_count": int(len(path0_pass))},
                  {k: results["random_gate_placebo"][k] for k in
                   ("p_value_expectancy", "p_value_total_r",
                    "expectancy_r_mean")})
    print("placebo", results["random_gate_placebo"], flush=True)
    pool.close()
    pool.join()

    # 11. DSR + G1
    def dsr_for(trades):
        r = trades["r_multiple"].to_numpy(float) if len(trades) else \
            np.array([])
        sr = float(r.mean() / r.std(ddof=1)) \
            if len(r) > 1 and r.std(ddof=1) > 0 else 0.0
        sr_var = float(np.var(list(config_sr.values()), ddof=1))
        dsr = cpcv.deflated_sharpe(
            sr, n_obs=max(len(r), 2), n_trials=ledger.count(),
            sr_var=sr_var,
            skew=float(pd.Series(r).skew()) if len(r) > 2 else 0.0,
            kurtosis=float(pd.Series(r).kurt() + 3) if len(r) > 3 else 3.0)
        return {"dsr": dsr, "sr_per_trade": sr, "n_obs_trades": int(len(r)),
                "n_trials_ledger": ledger.count(), "sr_var": sr_var}
    path0_lo_trades = pd.concat([split_trades_lo[si]
                                 for si in path0_split_ids]) \
        if any(len(split_trades_lo[si]) for si in path0_split_ids) \
        else path0_trades.iloc[0:0]
    results["dsr_meta"] = dsr_for(path0_trades)
    results["dsr_meta_longonly"] = dsr_for(path0_lo_trades)

    def g1(pooled_, dsr_):
        legs = {"median_expectancy_r_gt_0": bool(
                    pooled_["median_expectancy_r"] is not None
                    and pooled_["median_expectancy_r"] > 0),
                "paths_positive_ge_8": bool(pooled_["paths_positive"] >= 8),
                "pbo_le_0.20": bool(pbo["pbo"] <= 0.20),
                "dsr_ge_0.95": bool(dsr_["dsr"] >= 0.95)}
        return {**legs, "pass": bool(all(legs.values()))}
    results["g1_meta"] = g1(pooled, results["dsr_meta"])
    results["g1_meta_longonly_secondary"] = g1(
        pooled_lo, results["dsr_meta_longonly"])
    results["ledger_trials_total"] = ledger.count()
    RESULTS_PATH.write_text(json.dumps(results, indent=1, default=str))
    print(json.dumps({
        "models": list(models),
        "cpcv_median": pooled["median_expectancy_r"],
        "paths_positive": pooled["paths_positive"],
        "cpcv_median_longonly": pooled_lo["median_expectancy_r"],
        "paths_positive_longonly": pooled_lo["paths_positive"],
        "pbo": pbo["pbo"], "dsr": results["dsr_meta"]["dsr"],
        "dsr_longonly": results["dsr_meta_longonly"]["dsr"],
        "g1_meta": results["g1_meta"],
        "g1_longonly": results["g1_meta_longonly_secondary"],
        "path0": {k: path0_summary[k] for k in
                  ("n_trades", "expectancy_r", "total_r")},
        "wf_pooled": {k: wf_summary[k] for k in
                      ("n_trades", "expectancy_r", "total_r")},
        "null_p_exp": results["shuffled_label_null"]["p_value_expectancy"],
        "placebo_p_exp": results["random_gate_placebo"]
        ["p_value_expectancy"],
        "ledger": ledger.count()}, indent=1))
    return results


if __name__ == "__main__":
    main()

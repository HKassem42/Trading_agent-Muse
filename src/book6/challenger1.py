"""Book #6 challenger batch 1 — PRE-REGISTERED 2026-12-18 BEFORE any
batch-1 evaluation was run (Kass order: challengers that beat the
seated provisional get crowned in Book #6; improvement program:
goals/.../hidden_files/next-model-design/improvement-program-muse.md).

Seated provisional / champion: A+meta-longonly (trend rule donch>=0.80,
er72>=0.30 + binary ridge+ET meta gate, 12% coverage, shorts vetoed at
execution, meta TRAINED on long+short candidates). Champion CPCV path
expectancies are taken from the trial ledger trial 22 (median
+0.497R, 9/11 positive) — persisted, so no champion re-evaluation
trial is spent; pairing is against those recorded paths. (Refitting
the identical seated spec is machinery for challengers 1/5/6, not a
new config evaluation.)

Lockbox from 2026-06-19 is sliced off before any computation and
never read. Dev = 2018-01-01 .. 2026-06-18 18:00 decision rows.
No production/seated changes. Every challenger below is ONE ledger
trial; every shuffled-label null is ONE ledger trial.

Common evaluation (all challengers): nested CPCV exactly as stage 4 —
66 splits (12 groups, k=2, purge 20 / embargo 28 decision bars),
meta refit per split on that split's train candidates only
(label-overlap drop included), 11 paths, long-only execution
(short passes vetoed), fees 0.15%/side, seated exit policy unless
the challenger changes it. Reported per challenger: CPCV median +
mean path expectancy, paths positive, paired paths >= champion
(recorded trial-22 paths), path-0 (pre-declared diagnostics path)
n trades / total R / expectancy / 2021+ expectancy+n / turnover per
month (path-0 n / dev months) / largest single trade as share of
path-0 total R / gate pass rate.

THE BATCH (ranked; definitions frozen here before running):
1. Coverage widening, seated binary meta, long-only (3 trials):
   coverage 0.20 / 0.30 / 0.40. Threshold per split =
   max(p_break + 0.04, (1-coverage) quantile of calibrated inner-OOF
   q), strict >. Everything else seated.
2. Regression-on-R meta (2 trials): target clip(R, -2, +4) from the
   same candidate_trade labels; learners Ridge(alpha=1) +
   ExtraTreesRegressor(80, leaf=10, sqrt), 5-seed bootstrap bag,
   uniqueness weights, same imputer/clip/scaler/inner-OOF as binary.
   Gate: pred > max(0.05R hurdle, (1-coverage) quantile of inner-OOF
   pred), strict >. Coverage pre-declared 0.12 and 0.30 (NOT chosen
   from batch item 1 results). Base 28 features, long-only.
3. Orthogonal meta features (2 trials): base 28 + 10 features NOT in
   the primary rule / side-interactions the seated meta never sees
   (seated X has no side column), all causal at decision T:
     side_ret1        = side * ret1_volnorm
     side_ret4        = side * ret4_volnorm
     side_rsi6h_c     = side * (rsi6h-50)/50
     side_rsi1d_c     = side * (rsi1d-50)/50
     rsi6h_extreme    = max(0, |rsi6h-50|-20)/30
     sigma24_har      = aux HAR 24h vol level (fraction)
     dvol_minus_rv168 = DVOL (vol pts, bar T-1h) minus realized vol
                        annualized % (std 1h logret 168h *
                        sqrt(24*365)*100, bar T-1h); NA pre-DVOL,
                        median-imputed train-only like gated feats
     cand_age_log     = log1p(decision bars since previous candidate
                        of either side; first candidate NA)
     dist_since_prev  = side*(aux_close/prev candidate aux_close-1)
                        / aux_r_frac  (R units; first NA)
     side_ha6_run     = side * ha6_run/20
   3a binary meta (seated spec) + orthogonal, coverage 0.12.
   3b regression meta (item 2 spec) + orthogonal, coverage 0.12.
4. Loosen candidate generation, seated binary meta 12%, long-only
   (2 trials): 4a er72_min 0.30 -> 0.24 (donch 0.80);
   4b donchian_hi 0.80 -> 0.74 (er72 0.30; short mirror 0.26).
   New candidate pools are labeled through candidate_trade and the
   meta refit per split on the new pool; that labeling+fit is part
   of the single challenger trial each.
5. Sigma-cutting exit (1 trial): seated binary meta 12% long-only,
   execution-only change — partial take: first bar whose favorable
   extreme reaches +2R without the stop being touched that bar
   (pessimistic stop-first ordering unchanged), sell HALF of the
   current quantity (incl. any pyramid tranche already added) at
   the +2R level price, or at the bar open if it gapped beyond the
   level; fee charged; once per trade. Remainder keeps seated
   BE/trail/pyramid/stale exactly (pyramid adds remain full
   tranches). Meta training labels unchanged (seated spec otherwise).
6. Candidate C reversal entry timing (1 trial): seated binary meta
   12% long-only; entry timing only. EXACT pullback definition,
   frozen here: reference = aux_close at decision T (close of last
   closed 1h bar, T-1h). Examine the 6 closed 1h bars starting
   T, T+1h, ..., T+5h in order; the first bar whose CLOSE is at
   least 0.25R below reference (close <= ref*(1 - 0.25*r_frac),
   r_frac = max(sigma24_har, 0.02) at T) triggers entry at the
   NEXT bar's open (earliest T+1h, latest T+6h). No such bar ->
   candidate skipped entirely (no entry). Sizing aux (sigma/ATR)
   taken from decision T, not the delayed entry time. Exit policy
   seated. (Long-only batch; mirror would be close >=
   ref*(1+0.25*r_frac) for shorts, unused.)

Null test: for any challenger whose CPCV median beats the champion
median (+0.497R), shuffled-label null, 100 draws, path 0, full
refit per draw (stage-4 convention: shuffle seed = draw*100 +
split index within path 0), same gate/coverage/execution as the
challenger, long-only; for regression challengers the R target is
shuffled instead of binary y. p = (1 + #{null path-0 expectancy >=
observed path-0 expectancy}) / 101. Each null = 1 ledger trial.

Crown-eligible iff ALL: CPCV median >= champion median + 0.05R AND
>= 8/11 paired paths >= champion AND null p < 0.05 AND path-0
2021+ expectancy > 0 AND turnover <= 8/month AND no single trade
> 35% of path-0 total R. (Forward-shadow leg from the improvement
program still applies before any actual seat move; this batch only
judges eligibility. Nothing here seats or touches production.)

Run: PYTHONPATH=src .venv/bin/python -m book6.challenger1
Writes data/book6/challenger_batch1_results.json incrementally and
records each trial in data/book6/trial_ledger.json as it completes
(crash-safe: recorded descriptions are not double-counted on rerun;
their metrics are reloaded from the results file).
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
from book6.config import DESIGN_START, FEATURES_CORE, FEATURES_GATED, Book6Config
from book6.stage3 import pool_paths, summarize_trades
from book6.stage4 import _signals_from_pass, _test_candidates, _train_candidates

ROOT = Path(__file__).resolve().parents[2]
LEDGER_PATH = ROOT / "data" / "book6" / "trial_ledger.json"
RESULTS_PATH = ROOT / "data" / "book6" / "challenger_batch1_results.json"
WARMUP_START = "2017-01-01"
LABEL_HORIZON_DAYS = 60
N_NULL = 100
PULLBACK_R = 0.25
PULLBACK_BARS = 6

ORTH_NAMES = ("side_ret1", "side_ret4", "side_rsi6h_c", "side_rsi1d_c",
              "rsi6h_extreme", "sigma24_har", "dvol_minus_rv168",
              "cand_age_log", "dist_since_prev", "side_ha6_run")

G: dict = {}


# ------------------------------------------------------------ pure helpers
def pullback_entry_time(decision_time, side: int, ref_close: float,
                        r_frac: float, closes: pd.Series):
    """Candidate C timing (pre-registered definition in module
    docstring). closes: hourly close series indexed by bar start.
    Returns entry bar start Timestamp or None (skip)."""
    t = pd.Timestamp(decision_time)
    for k in range(PULLBACK_BARS):
        bar_start = t + pd.Timedelta(hours=k)
        if bar_start not in closes.index:
            return None
        c = float(closes.loc[bar_start])
        if np.isnan(c):
            continue
        if side * (c / ref_close - 1.0) <= -PULLBACK_R * r_frac:
            return bar_start + pd.Timedelta(hours=1)
    return None


def orthogonal_features(feats: pd.DataFrame, cand_pos, sides,
                        dvol_minus_rv: pd.Series) -> np.ndarray:
    """10 orthogonal meta features at candidate rows (see docstring).
    dvol_minus_rv: hourly series indexed by bar start; sampled at
    decision-1h (last closed bar)."""
    pos = np.asarray(cand_pos, int)
    side = np.asarray(sides, float)
    f = feats.iloc[pos]
    n = len(pos)
    age = np.full(n, np.nan)
    dist = np.full(n, np.nan)
    closes = f["aux_close"].to_numpy(float)
    r_frac = f["aux_r_frac"].to_numpy(float)
    for i in range(1, n):
        age[i] = np.log1p(pos[i] - pos[i - 1])
        dist[i] = side[i] * (closes[i] / closes[i - 1] - 1.0) / r_frac[i]
    dmr = dvol_minus_rv.reindex(
        feats.index[pos] - pd.Timedelta(hours=1)).to_numpy(float)
    cols = [
        side * f["ret1_volnorm"].to_numpy(float),
        side * f["ret4_volnorm"].to_numpy(float),
        side * (f["rsi6h"].to_numpy(float) - 50.0) / 50.0,
        side * (f["rsi1d"].to_numpy(float) - 50.0) / 50.0,
        np.maximum(0.0, np.abs(f["rsi6h"].to_numpy(float) - 50.0) - 20.0) / 30.0,
        f["aux_sigma24_har"].to_numpy(float),
        dmr,
        age,
        dist,
        side * f["ha6_run"].to_numpy(float) / 20.0,
    ]
    return np.column_stack(cols)


def dvol_minus_rv_series(warm_bars: pd.DataFrame,
                         dvol: pd.DataFrame) -> pd.Series:
    """DVOL minus annualized realized vol (168h), vol points, hourly."""
    logret = np.log(warm_bars["close"]).diff()
    rv_ann_pct = logret.rolling(168, min_periods=168).std() \
        * np.sqrt(24 * 365) * 100.0
    dv = dvol["dvol"].reindex(warm_bars.index) if dvol is not None \
        and not dvol.empty else pd.Series(np.nan, index=warm_bars.index)
    return dv - rv_ann_pct


def crown_eligible(m: dict, champion_median: float) -> dict:
    legs = {
        "median_ge_champion_plus_0.05": bool(
            m["median_expectancy_r"] is not None
            and m["median_expectancy_r"] >= champion_median + 0.05),
        "paired_paths_ge_8": bool(m["paired_paths_ge_champion"] >= 8),
        "null_p_lt_0.05": bool(m.get("null_p") is not None
                               and m["null_p"] < 0.05),
        "from2021_gt_0": bool(m["path0_from2021_expectancy_r"] is not None
                              and m["path0_from2021_expectancy_r"] > 0),
        "turnover_le_8": bool(m["turnover_per_month"] <= 8.0),
        "max_trade_share_le_0.35": bool(
            m["max_trade_share_of_total_r"] is not None
            and m["max_trade_share_of_total_r"] <= 0.35),
    }
    return {**legs, "eligible": bool(all(legs.values()))}


# ------------------------------------------------------------------ workers
def _label_task(task):
    pool_name, cand_pos = task
    pool = G["pools"][pool_name]
    feats, bars, aux = G["feats"], G["dev_bars"], G["aux"]
    t = feats.index[cand_pos]
    side = int(pool["signals"]["side"].iloc[cand_pos])
    end = min(t + pd.Timedelta(days=LABEL_HORIZON_DAYS), G["lockbox_start"])
    sl = bars[(bars.index >= t) & (bars.index < end)]
    out = bt.candidate_trade(sl, t, side, G["cfg"],
                             sigma24_har=float(aux["sigma24_har"].loc[t]),
                             atr=float(aux["atr"].loc[t]))
    if out is None:
        return pool_name, cand_pos, None
    return pool_name, cand_pos, {
        "y": int(out["win"]), "r": float(out["r_multiple"]),
        "exit_time": str(out["exit_time"]),
        "truncated": bool(out["exit_reason"] == "end")}


def _fit_task(task):
    """(pool, x_key, kind, train_idx, test_idx, y_override, r_override)
    kind: 'binary' | 'regression'. Returns test scores + threshold
    inputs (oof + p_break for binary; oof_pred for regression)."""
    pool_name, x_key, kind, tr, te, y_over, r_over = task
    cand = G["pools"][pool_name]["cand"]
    X = G["pools"][pool_name][x_key]
    if kind == "binary":
        y = cand["y"].to_numpy(int)[tr] if y_over is None \
            else np.asarray(y_over)
        gate = meta.fit_gate(X[tr], y, cand["r"].to_numpy(float)[tr],
                             cand["time"].iloc[tr],
                             cand["exit_time"].iloc[tr])
        q = meta.predict_gate(gate, X[te]) if len(te) else np.array([])
        return {"score": q, "oof": gate["oof_cal"],
                "p_break": gate["p_break"], "oof_auc": gate["oof_auc"]}
    r = cand["r"].to_numpy(float)[tr] if r_over is None \
        else np.asarray(r_over, float)
    gate = meta.fit_gate_regression(X[tr], r, cand["time"].iloc[tr],
                                    cand["exit_time"].iloc[tr])
    pred = meta.predict_gate_regression(gate, X[te]) if len(te) \
        else np.array([])
    return {"score": pred, "oof": gate["oof_pred"],
            "p_break": None, "oof_rank_ic": gate["oof_rank_ic"]}


def _threshold(fit: dict, kind: str, coverage: float) -> float:
    if kind == "binary":
        qq = meta.coverage_quantile(
            fit["oof"][~np.isnan(fit["oof"])], coverage)
        return meta.gate_threshold(fit["p_break"], meta.MARGIN, qq)
    return meta.regression_threshold(meta.REG_HURDLE_R, fit["oof"], coverage)


def _decisions_for(pool_name, passed_idx, execution: str):
    """(decisions_df, aux_df) for passed candidates, long-only.
    execution: 'seated' | 'partial' | 'timing' (partial differs only
    in cfg, handled by caller)."""
    cand = G["pools"][pool_name]["cand"]
    feats, aux = G["feats"], G["aux"]
    rows, aux_rows = [], {}
    seen = set()
    for ci in passed_idx:
        s = int(cand["side"].iloc[ci])
        if s < 0:
            continue
        t = feats.index[int(cand["pos"].iloc[ci])]
        entry_t = t
        if execution == "timing":
            entry_t = pullback_entry_time(
                t, s, float(feats["aux_close"].loc[t]),
                float(feats["aux_r_frac"].loc[t]), G["dev_closes"])
            if entry_t is None or entry_t >= G["lockbox_start"]:
                continue
        if entry_t in seen:
            continue
        seen.add(entry_t)
        rows.append((entry_t, s))
        aux_rows[entry_t] = aux.loc[t]
    dec = pd.DataFrame({"side": [s for _, s in rows]},
                       index=pd.DatetimeIndex([t for t, _ in rows]))
    aux_df = pd.DataFrame(aux_rows).T
    aux_df.index = pd.DatetimeIndex(list(aux_rows.keys()))
    aux_df = aux_df.astype(float) if len(aux_df) else \
        pd.DataFrame(columns=["sigma24_har", "atr"],
                     index=pd.DatetimeIndex([]))
    return dec, aux_df


def _bt_task(task):
    pool_name, passed_idx, execution = task
    dec, aux_df = _decisions_for(pool_name, passed_idx, execution)
    if len(dec) == 0:
        return pd.DataFrame(columns=["r_multiple", "side", "net_pnl",
                                     "decision_time"])
    cfg = replace(G["cfg"], allow_shorts=False,
                  partial_take_r=2.0 if execution == "partial" else None)
    t0 = dec.index.min()
    t1 = dec.index.max() + pd.Timedelta(days=60)
    bars = G["dev_bars"][(G["dev_bars"].index >= t0)
                         & (G["dev_bars"].index < t1)]
    res = bt.run_backtest(bars, dec, cfg, aux=aux_df)
    if res.open_position is not None:
        res = bt.run_backtest(G["dev_bars"], dec, cfg, aux=aux_df)
    return res.trades


# ------------------------------------------------------------------ runner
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
    dvol = bd.load_dvol()
    feats_all = bf.build_features(warm_bars, dvol=dvol)
    feats = feats_all[(feats_all.index >= DESIGN_START)
                      & (feats_all.index < lockbox_start)]
    assert feats.index.max() < lockbox_start
    assert dev_bars.index.max() < lockbox_start
    aux = bt.aux_from_features(feats)
    cfg = Book6Config()
    n = len(feats)
    dev_months = (feats.index.max() - feats.index.min()).days / 30.4375
    dmr = dvol_minus_rv_series(warm_bars, dvol)

    ledger = cpcv.TrialLedger(LEDGER_PATH)
    entries = ledger.entries()
    champ = next(e for e in entries if e["trial_id"] == 22)
    champ_paths = champ["metrics"]["path_expectancy_r"]
    champ_median = champ["metrics"]["median_expectancy_r"]
    recorded = {e["description"] for e in entries}
    results = json.loads(RESULTS_PATH.read_text()) \
        if RESULTS_PATH.exists() else {}
    results.setdefault("champion", {"trial_id": 22,
                                    "median_expectancy_r": champ_median,
                                    "path_expectancy_r": champ_paths})
    results.setdefault("challengers", {})

    def save():
        RESULTS_PATH.write_text(json.dumps(results, indent=1, default=str))

    def record(desc, config, metrics):
        if desc in recorded:
            print("ledger skip (already recorded):", desc, flush=True)
            return -1
        recorded.add(desc)
        return ledger.record(desc, config, metrics)

    base_X = feats[list(FEATURES_CORE) + list(FEATURES_GATED)].to_numpy(float)
    base_X = np.column_stack(
        [base_X, np.isnan(feats["dvol_z"].to_numpy(float)).astype(float)])

    pool_defs = {
        "base": rule.RuleParams(),
        "er24": replace(rule.RuleParams(), er72_min=0.24),
        "donch74": replace(rule.RuleParams(), donchian_hi=0.74),
    }
    pools = {}
    for name, params in pool_defs.items():
        signals = rule.trend_signals(feats, params)
        cand_pos = np.where(signals["side"].to_numpy() != 0)[0]
        pools[name] = {"params": params, "signals": signals,
                       "cand_pos": cand_pos}
    assert int((pools["base"]["signals"]["side"] == 1).sum()) == 460
    assert int((pools["base"]["signals"]["side"] == -1).sum()) == 298
    G.update(feats=feats, dev_bars=dev_bars, aux=aux, cfg=cfg,
             lockbox_start=lockbox_start, pools=pools,
             dev_closes=dev_bars["close"])

    # candidate labels for all three pools (machinery; the loosened
    # pools' labeling is part of their single challenger trial)
    pool = mp.get_context("fork").Pool(4)
    label_tasks = [(name, int(p)) for name in pool_defs
                   for p in pools[name]["cand_pos"]]
    label_out = {(nm, p): lab for nm, p, lab in
                 pool.map(_label_task, label_tasks)}
    for name, pdef in pools.items():
        rows = []
        for pos in pdef["cand_pos"]:
            lab = label_out[(name, int(pos))]
            rows.append({"pos": int(pos), "time": feats.index[pos],
                         "side": int(pdef["signals"]["side"].iloc[pos]),
                         "y": lab["y"] if lab else None,
                         "r": lab["r"] if lab else None,
                         "exit_time": pd.Timestamp(lab["exit_time"])
                         if lab else pd.NaT,
                         "truncated": lab["truncated"] if lab else True})
        cand = pd.DataFrame(rows)
        pdef["cand"] = cand
        pdef["X_base"] = base_X[pdef["cand_pos"]]
        print(f"pool {name}: {len(cand)} candidates "
              f"({int((cand['side']==1).sum())}L/"
              f"{int((cand['side']==-1).sum())}S) "
              f"mean_r={cand.loc[~cand['truncated'],'r'].mean():.4f}",
              flush=True)
    # orthogonal X for base pool
    orth = orthogonal_features(feats, pools["base"]["cand_pos"],
                               pools["base"]["cand"]["side"].to_numpy(),
                               dmr)
    pools["base"]["X_orth"] = np.column_stack([pools["base"]["X_base"], orth])
    pool.close(); pool.join()
    pool = mp.get_context("fork").Pool(4)   # refork with cand/X in G

    splits = cpcv.cpcv_splits(n)
    groups = cpcv.make_groups(n, 12)
    group_intervals = [(feats.index[g[0]], feats.index[g[-1]])
                       for g in groups]
    paths_idx = cpcv.cpcv_paths()
    path0_ids = paths_idx[0]

    def split_tt(pool_name):
        cand = pools[pool_name]["cand"]
        out = []
        for s in splits:
            intervals = [group_intervals[g] for g in s.test_groups]
            out.append((_train_candidates(cand, s.train_idx, intervals),
                        _test_candidates(cand, s.test_idx)))
        return out

    split_tts = {name: split_tt(name) for name in pool_defs}

    def evaluate(key, desc, pool_name, kind, x_key, coverage, execution,
                 fits, config_extra):
        """fits: per-split fit dicts aligned with splits. One trial."""
        if key in results["challengers"] and desc in recorded:
            print("skip done:", key, flush=True)
            return results["challengers"][key]
        tt = split_tts[pool_name]
        passed_per_split, pass_counts, test_counts = [], [], []
        for (tr, te), fit in zip(tt, fits):
            thr = _threshold(fit, kind, coverage)
            passed = te[meta.apply_gate(fit["score"], thr)]
            passed_per_split.append(passed)
            pass_counts.append(int((pools[pool_name]["cand"]["side"]
                                    .iloc[passed] == 1).sum()))
            test_counts.append(len(te))
        split_trades = pool.map(
            _bt_task, [(pool_name, p, execution)
                       for p in passed_per_split])
        pooled = pool_paths([[split_trades[i] for i in p]
                             for p in paths_idx])
        path0_trades = pd.concat(
            [split_trades[i] for i in path0_ids
             if len(split_trades[i])]) if any(
            len(split_trades[i]) for i in path0_ids) else \
            pd.DataFrame(columns=["r_multiple", "side", "net_pnl",
                                  "decision_time"])
        s0 = summarize_trades(path0_trades)
        from2021 = path0_trades[pd.to_datetime(
            path0_trades["decision_time"]) >= "2021-01-01"] \
            if len(path0_trades) else path0_trades
        s21 = summarize_trades(from2021)
        exps = pooled["path_expectancy_r"]
        paired = int(sum(1 for e, c in zip(exps, champ_paths)
                         if e is not None and e >= c))
        max_share = None
        if len(path0_trades) and s0["total_r"] > 0:
            max_share = float(path0_trades["r_multiple"].max()
                              / s0["total_r"])
        diag = {}
        if kind == "binary":
            diag["oof_auc_median"] = float(np.median(
                [f["oof_auc"] for f in fits]))
        else:
            diag["oof_rank_ic_median"] = float(np.median(
                [f["oof_rank_ic"] for f in fits]))
        m = {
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
            "long_pass_rate_of_candidates": float(
                np.sum(pass_counts) / np.sum(test_counts)),
            **diag,
        }
        config = {"batch": "challenger1", "pool": pool_name,
                  "rule": asdict(pools[pool_name]["params"]),
                  "meta_kind": kind, "features": x_key,
                  "coverage": coverage, "execution": execution,
                  "fee": cfg.fee, "longonly": True,
                  "dev": [str(feats.index.min()), str(feats.index.max())],
                  "lockbox_start": str(lockbox_start),
                  "sub_runs": 66, "purge": 20, "embargo": 28,
                  **config_extra}
        tid = -1 if desc is None else record(desc, config, {
            k: m[k] for k in ("median_expectancy_r", "mean_expectancy_r",
                              "paths_positive", "paired_paths_ge_champion",
                              "path_expectancy_r", "path0_n_trades",
                              "path0_total_r", "path0_expectancy_r",
                              "path0_from2021_expectancy_r",
                              "turnover_per_month",
                              "max_trade_share_of_total_r")})
        m["trial_id"] = tid
        m["description"] = desc
        results["challengers"][key] = m
        save()
        print(f"{key}: median={m['median_expectancy_r']:.4f} "
              f"mean={m['mean_expectancy_r']:.4f} "
              f"pos={m['paths_positive']}/11 paired={paired}/11 "
              f"path0 n={s0['n_trades']} totR={s0['total_r']:.2f} "
              f"2021+={s21['expectancy_r']} trial={tid}", flush=True)
        return m

    def fit_set(pool_name, kind, x_key):
        tt = split_tts[pool_name]
        return pool.map(_fit_task,
                        [(pool_name, x_key, kind, tr, te, None, None)
                         for tr, te in tt])

    def all_done(pairs):
        return all(k in results["challengers"] and d in recorded
                   for k, d in pairs)

    # ---- 1/5/6 share seated binary fits on base pool
    _base_bin_pairs = [
        ("coverage20", "challenger1 coverage 20% binary meta longonly CPCV"),
        ("coverage30", "challenger1 coverage 30% binary meta longonly CPCV"),
        ("coverage40", "challenger1 coverage 40% binary meta longonly CPCV"),
        ("partial_exit",
         "challenger1 partial take half at +2R seated meta longonly CPCV"),
        ("pullback_timing",
         "challenger1 candidate C pullback timing seated meta longonly CPCV")]
    if all_done(_base_bin_pairs) and \
            results.get("sanity_matches_trial22") is not None:
        print("skip fit set base/binary (all recorded)", flush=True)
        fits_base_bin = None
    else:
        fits_base_bin = fit_set("base", "binary", "X_base")
    # sanity: 12% long-only from these fits should reproduce trial 22
    # paths (identical spec/seeds); reported, not a new trial.
    if fits_base_bin is not None:
        sanity = evaluate(
            "_sanity_seated12", None, "base", "binary",
            "X_base", 0.12, "seated", fits_base_bin, {})
        # sanity is not a challenger and spends no trial (desc=None)
        results["challengers"].pop("_sanity_seated12", None)
        results["sanity_seated12_path_expectancy_r"] = \
            sanity["path_expectancy_r"]
        results["sanity_matches_trial22"] = bool(np.allclose(
            sanity["path_expectancy_r"], champ_paths, atol=1e-9))
        save()
        print("sanity seated12 matches trial22:",
              results["sanity_matches_trial22"], flush=True)

    for cov in (0.20, 0.30, 0.40):
        evaluate(f"coverage{int(cov*100)}",
                 f"challenger1 coverage {cov:.0%} binary meta longonly CPCV",
                 "base", "binary", "X_base", cov, "seated", fits_base_bin,
                 {"margin": meta.MARGIN})
    evaluate("partial_exit",
             "challenger1 partial take half at +2R seated meta longonly CPCV",
             "base", "binary", "X_base", 0.12, "partial", fits_base_bin,
             {"partial_take_r": 2.0, "partial_frac": 0.5})
    evaluate("pullback_timing",
             "challenger1 candidate C pullback timing seated meta longonly CPCV",
             "base", "binary", "X_base", 0.12, "timing", fits_base_bin,
             {"pullback_r": PULLBACK_R, "pullback_bars": PULLBACK_BARS})

    # ---- 2 regression meta
    fits_base_reg = None if all_done([
        ("regression12",
         "challenger1 regression-on-R meta coverage 12% longonly CPCV"),
        ("regression30",
         "challenger1 regression-on-R meta coverage 30% longonly CPCV")]) \
        else fit_set("base", "regression", "X_base")
    for cov in (0.12, 0.30):
        evaluate(f"regression{int(cov*100)}",
                 f"challenger1 regression-on-R meta coverage {cov:.0%} longonly CPCV",
                 "base", "regression", "X_base", cov, "seated",
                 fits_base_reg,
                 {"clip_r": list(meta.REG_CLIP),
                  "hurdle_r": meta.REG_HURDLE_R})

    # ---- 3 orthogonal features
    fits_orth_bin = None if all_done([
        ("orth_binary12",
         "challenger1 orthogonal features binary meta 12% longonly CPCV")]) \
        else fit_set("base", "binary", "X_orth")
    evaluate("orth_binary12",
             "challenger1 orthogonal features binary meta 12% longonly CPCV",
             "base", "binary", "X_orth", 0.12, "seated", fits_orth_bin,
             {"orth_features": list(ORTH_NAMES), "margin": meta.MARGIN})
    fits_orth_reg = None if all_done([
        ("orth_regression12",
         "challenger1 orthogonal features regression meta 12% longonly CPCV")]) \
        else fit_set("base", "regression", "X_orth")
    evaluate("orth_regression12",
             "challenger1 orthogonal features regression meta 12% longonly CPCV",
             "base", "regression", "X_orth", 0.12, "seated", fits_orth_reg,
             {"orth_features": list(ORTH_NAMES),
              "clip_r": list(meta.REG_CLIP),
              "hurdle_r": meta.REG_HURDLE_R})

    # ---- 4 loosened candidate generation
    for pool_name, key, desc in (
            ("er24", "loosen_er24",
             "challenger1 loosen er72 0.24 seated meta longonly CPCV"),
            ("donch74", "loosen_donch74",
             "challenger1 loosen donch 0.74 seated meta longonly CPCV")):
        fits = None if all_done([(key, desc)]) \
            else fit_set(pool_name, "binary", "X_base")
        evaluate(key, desc, pool_name, "binary", "X_base", 0.12,
                 "seated", fits, {"margin": meta.MARGIN,
                                  "n_candidates": int(
                                      len(pools[pool_name]["cand"]))})

    # ---- nulls for challengers beating champion median
    spec_of = {
        "coverage20": ("base", "binary", "X_base", 0.20, "seated"),
        "coverage30": ("base", "binary", "X_base", 0.30, "seated"),
        "coverage40": ("base", "binary", "X_base", 0.40, "seated"),
        "partial_exit": ("base", "binary", "X_base", 0.12, "partial"),
        "pullback_timing": ("base", "binary", "X_base", 0.12, "timing"),
        "regression12": ("base", "regression", "X_base", 0.12, "seated"),
        "regression30": ("base", "regression", "X_base", 0.30, "seated"),
        "orth_binary12": ("base", "binary", "X_orth", 0.12, "seated"),
        "orth_regression12": ("base", "regression", "X_orth", 0.12,
                              "seated"),
        "loosen_er24": ("er24", "binary", "X_base", 0.12, "seated"),
        "loosen_donch74": ("donch74", "binary", "X_base", 0.12, "seated"),
    }
    # shuffled fits are identical across challengers sharing
    # (pool, kind, features) — cache and reuse (deterministic seeds;
    # threshold/execution still applied per challenger)
    null_fit_cache: dict = {}
    for key, (pool_name, kind, x_key, cov, execution) in spec_of.items():
        m = results["challengers"][key]
        if m["median_expectancy_r"] is None or \
                m["median_expectancy_r"] <= champ_median:
            m["null_p"] = None
            m["null_note"] = "not run: median did not beat champion"
            continue
        if "null_p" in m and m["null_p"] is not None:
            continue
        cand = pools[pool_name]["cand"]
        tt0 = [split_tts[pool_name][i] for i in path0_ids]
        tasks = []
        for draw in range(N_NULL):
            for si, (tr, te) in enumerate(tt0):
                if kind == "binary":
                    y_shuf = meta.shuffled_labels(
                        cand["y"].to_numpy(int)[tr], seed=draw * 100 + si)
                    tasks.append((pool_name, x_key, kind, tr, te,
                                  y_shuf, None))
                else:
                    r_shuf = meta.shuffled_labels(
                        cand["r"].to_numpy(float)[tr],
                        seed=draw * 100 + si)
                    tasks.append((pool_name, x_key, kind, tr, te,
                                  None, r_shuf))
        cache_key = (pool_name, kind, x_key)
        if cache_key in null_fit_cache:
            fits_null = null_fit_cache[cache_key]
            print(f"null {key}: reusing cached shuffled fits", flush=True)
        else:
            # chunked + disk-checkpointed (VM restarts killed this
            # twice): scores/OOF/p_break only, resume by task count
            ckpt = ROOT / "data" / "book6" / (
                f"null_cache_{pool_name}_{kind}_{x_key}.json")
            fits_null = []
            if ckpt.exists():
                for f in json.loads(ckpt.read_text()):
                    fits_null.append({
                        "score": np.array(f["score"], float),
                        "oof": np.array([np.nan if v is None else v
                                         for v in f["oof"]], float),
                        "p_break": f["p_break"]})
                print(f"null {key}: resumed {len(fits_null)}/"
                      f"{len(tasks)} checkpointed fits", flush=True)
            while len(fits_null) < len(tasks):
                chunk = tasks[len(fits_null):len(fits_null) + 60]
                fits_null.extend(pool.map(_fit_task, chunk))
                ckpt.write_text(json.dumps([{
                    "score": f["score"].tolist(),
                    "oof": [None if np.isnan(v) else float(v)
                            for v in f["oof"]],
                    "p_break": f["p_break"]} for f in fits_null]))
                print(f"null {key}: {len(fits_null)}/{len(tasks)} fits",
                      flush=True)
            null_fit_cache[cache_key] = fits_null
        bt_tasks = []
        for draw in range(N_NULL):
            for si, (tr, te) in enumerate(tt0):
                fit = fits_null[draw * len(tt0) + si]
                thr = _threshold(fit, kind, cov)
                passed = te[meta.apply_gate(fit["score"], thr)]
                bt_tasks.append((pool_name, passed, execution))
        # null path-0 pools per-split backtests exactly like the
        # observed path-0 assembly (tighter pairing than stage 4's
        # single-backtest null assembly).
        split_null_trades = pool.map(_bt_task, bt_tasks)
        null_trades = []
        for draw in range(N_NULL):
            frames = [split_null_trades[draw * len(tt0) + si]
                      for si in range(len(tt0))]
            frames = [t for t in frames if len(t)]
            null_trades.append(pd.concat(frames) if frames else
                               pd.DataFrame(columns=["r_multiple"]))
        null_exp = np.array([summarize_trades(t)["expectancy_r"]
                             if len(t) else np.nan for t in null_trades])
        null_tot = np.array([float(t["r_multiple"].sum()) if len(t)
                             else 0.0 for t in null_trades])
        obs = m["path0_expectancy_r"]
        p_exp = float((1 + int(np.nansum(null_exp >= obs))) / (N_NULL + 1))
        p_tot = float((1 + int((null_tot >= m["path0_total_r"]).sum()))
                      / (N_NULL + 1))
        desc = f"challenger1 shuffled-label null 100x path0 {key}"
        tid = record(desc, {"batch": "challenger1", "challenger": key,
                            "pool": pool_name, "meta_kind": kind,
                            "features": x_key, "coverage": cov,
                            "execution": execution, "sub_runs": N_NULL,
                            "path": 0, "longonly": True,
                            "lockbox_start": str(lockbox_start)},
                     {"p_value_expectancy": p_exp,
                      "p_value_total_r": p_tot,
                      "expectancy_r_mean": float(np.nanmean(null_exp)),
                      "observed_path0_expectancy_r": obs})
        m["null_p"] = p_exp
        m["null_p_total_r"] = p_tot
        m["null_expectancy_mean"] = float(np.nanmean(null_exp))
        m["null_trial_id"] = tid
        save()
        print(f"null {key}: p={p_exp:.3f} mean={np.nanmean(null_exp):.4f} "
              f"obs={obs:.4f} trial={tid}", flush=True)

    for key, m in results["challengers"].items():
        m.setdefault("null_p", None)
        m["crown"] = crown_eligible(m, champ_median)
    results["ledger_trials_total"] = ledger.count()
    save()
    pool.close(); pool.join()
    print(json.dumps({k: {"median": v["median_expectancy_r"],
                          "paired": v["paired_paths_ge_champion"],
                          "null_p": v.get("null_p"),
                          "eligible": v["crown"]["eligible"]}
                      for k, v in results["challengers"].items()},
                     indent=1))
    print("ledger", ledger.count(), "/150")
    return results


if __name__ == "__main__":
    main()

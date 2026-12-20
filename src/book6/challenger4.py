"""Book #6 batch 4 — PRE-REGISTERED 2026-12-19 before any batch-4
evaluation. Spec: claude-round6-converged-2026-12-19.md + batch3.md
(hidden_files/next-model-design/). Ledger 53 at start; batch 4 <=2
trials (<=55), 0 trials unless a gate below passes. No seat /
production change; lockbox (from 2026-06-19) sliced off before any
computation and never read (2017 warmup for causal features, exactly
challenger3.load_all). Washout exclusion 2026-12-18 is after dev end
/ inside lockbox; date filter applied anyway. Shorts: none in batch 4
(long/flat final per round 6).

Frozen interpretations where the converged doc was ambiguous:

SANITY (0 trials): ungated base path0 must reproduce batch-2/3
headline n=155 total +45.66R, 2021+ n=95 exp +0.148R, and the fast
simulator must exact-match the real backtester (challenger3
.validate_sim), or the run stops before anything else is trusted.

1) W-EP WASHOUT EPISODES (count check first, 0 trials; trial only if
   episodes >= 30, then exactly 1 ledger trial):
   - Eligibility = batch-3 T4 eligibility verbatim (challenger3
     .washout_prep): depth=(168h rolling high - close)/ATR24(1h) at
     1h bar close >= 90th pct of depth over trailing 3y (rolling,
     min 1y warmup). Dev 1h bars only.
   - Episodes: merge eligible bars whose successive timestamps are
     <=24h apart into one episode (span = first..last eligible bar).
   - If episodes < 30: NO trial, no trade outcomes computed; logged
     dataset only (counts/sizes/flip availability). No further rungs.
   - If episodes >= 30: entry signal = first HA-1h green flip
     (HA close>HA open, <= on prior bar; HA recursion on 2017+ warmup
     bars, causal) inside the episode span, <=1 signal/episode;
     entry next 1h bar open, long-only, seated exit stack exactly
     batch-3 T4 (risk 0.25%/R, 1R=max(sigma24 HAR,2%) and trail
     2xATR from last decision row <= entry, BE+0.30% at +1R, trail
     past +2R, pyramid +1R/+2R, stale 96h<+0.5R, cooldown 24h,
     breaker 3-in-72h->24h, rt cap 15/mo, fees 0.15%/side,
     force-close dev end), 2026-12-18 entries excluded.
   - Placebo: 1000 draws; per draw, one uniformly random eligible
     bar from EACH matched episode (episodes that produced a W-ep
     signal), entry next 1h open, identical exits/blocking.
     placebo-adj exp = obs exp - mean placebo exp; p on total R =
     (1+#{placebo total>=obs total})/1001.
   - Bar (all): executed n>=30; placebo-adj exp>=+0.10R; p<0.10;
     Pfull>=0.80 (crown-v3 posterior: prior N(0,0.15^2), likelihood
     sd 1.6R/trade); ex-top3 total>0; top trade share<=35%.
     Fail = no further washout rungs. Crown v3 also requires the
     >=30d/>=95% recorder leg (none exists -> no crown/seat change).

2) INFO SCREENS (0 trials; <=3 conditioners, outcome trend premium):
   - Rows: 6h decision rows 2021-01-01..dev end (all three screens
     2021+; DVOL only exists 2021+). Conditioners causal at decision
     time T (sampled at T-1h): (a) DVOL pct = trailing percentile
     rank of Deribit DVOL 1h close over trailing 4320h, min 720h
     (mirrors rv pct construction; DVOL csv sliced < lockbox before
     any use; coverage reported); (b) rv24_pct = existing feature
     (rolling 4320h rank pct of rv24, min 720h); (c) volume regime =
     existing vol_z_how (log-volume z vs same hour-of-week, prior
     26 weeks, current excluded).
   - Outcome: trend premium per conditioner tercile = mean 24-bar
     forward drift % (aux_close shift -24 decision bars = 144h,
     batch-3 P1 definition) on long trend-ON rows (EMA24 dist>0 and
     EMA72 dist>EMA24 dist) in the tercile MINUS mean forward drift
     on ALL rows in the tercile, in pp. Tercile cutoffs = pooled
     2021+ conditioner quantiles (1/3, 2/3) over rows with
     conditioner+outcome present; same cutoffs in both halves.
     Halves: 2021-01-01..midpoint and midpoint..dev end, midpoint =
     2021-01-01 + (lockbox_start - 2021-01-01)/2.
   - Gate (all): full-2021+ tercile premiums strictly monotone
     (either direction) AND each half strictly monotone in the SAME
     direction AND Jonckheere-Terpstra two-sided permutation p<0.10
     (2000 permutations, seed 20261219; JT on forward drift of long
     trend-ON rows grouped by conditioner tercile; two-sided because
     direction is not pre-declared).
   - If >=1 screen passes: exactly ONE trial (ledger +1). Selection
     pre-registered: smallest JT p, ties broken DVOL > rv24 >
     volume. RULE PRE-REGISTERED HERE, before any trade outcome is
     evaluated: SKIP base-long signals whose conditioner value at
     the decision row falls in the worst tercile (lowest full-2021+
     trend premium; cutoffs as frozen by the screen); conditioner
     NaN -> keep (base behaviour, no information). Everything else
     = ungated base longs, CPCV 66 splits / 11 paths / path0,
     seated exits, risk 0.5%/R, fees 0.15%/side. Config (incl.
     conditioner, cutoffs, worst tercile) is hash-printed before
     evaluation and carried into the ledger. Note: screen cutoffs
     are pooled in-sample quantiles (stated caveat; recorder leg
     still blocks any crown).
   - Trial bar (all): paired year-block bootstrap vs base path0
     share>0 >=0.90 (batch-2/3 machinery, B=20000); 2021+ paired
     d>=0 R/base-trade; top share<=35%. Crown v3 legs reported
     (placebo/null leg = screen JT p); recorder leg unmet -> no
     crown/seat change regardless.
   - If no screen passes: 0 trials from this section.

3) CLAUDE DIAGNOSTICS (0 trials, descriptive only):
   - D_R: per CPCV path (11), max peak-to-trough drawdown of the
     cumulative-R curve of that path's base-long trades in entry
     order, in R (positive magnitude); median + p95 (numpy linear
     percentile) + all 11 values.
   - Yearly trend-premium series: batch-3 P1 by-year table verbatim
     (trend-ON minus unconditional 24-bar drift, pp; 2026 partial
     to dev end).
   - Base 2021+ by year: path0 trades by entry year (n/total/exp);
     full-dev sequential version in json too.
   - Time-in-market %: sum of path0 hold_hours / dev span hours
     (full-dev version in json too).
   - Fees: paper fee 0.15%/side is an assumption, venue tiers are
     UNVERIFIED and not invented. Sensitivity only, analytic,
     holding fills fixed: actual path0 fees in R/trade, and saving
     per -0.05%/side = (0.0005/0.0015) x actual fee R/trade
     (converged-doc approximation ~+0.04R/trade stated alongside).
"""
from __future__ import annotations

import json
import multiprocessing as mp
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from book6 import data as bd, features as bf
from book6.challenger3 import (G, LEDGER, OUT_DIR, Sim, base_long_builder,
                               cand_signals, config_hash, cpcv_setup,
                               crown_ruling, evaluate_cpcv, load_all,
                               paired_d_2021, placebo_p, pregate_p1,
                               slice_stats, trade_stats, trial_record,
                               validate_sim, washout_prep, washout_signals,
                               _jt_stat, _placebo_summary)
from book6.challenger2_longs import year_block_bootstrap

T0 = time.time()
EP_MATCHED: list = []  # fork-shared placebo input (W-ep)


def _ts(msg):
    print(f"[{time.time()-T0:7.1f}s] {msg}", flush=True)


WEP_CONFIG = {"batch": "batch4", "trial": "W-ep",
              "eligibility": "batch3 T4 depth>=90th pct trailing-3y",
              "episodes": "merge eligible gaps<=24h; run only if >=30",
              "entry": "first HA1h green flip in episode span, "
                       "next 1h open, <=1/episode",
              "risk_per_r": 0.0025, "cooldown_h": 24,
              "placebo": "random eligible bar within matched "
                         "episodes, 1000 draws",
              "exclude": "2026-12-18 (outside dev)"}
INFO_RULE = ("skip base-long signals in worst conditioner tercile "
             "(lowest 2021+ trend premium); NaN conditioner -> keep")


# ------------------------------------------------------------- W-ep
def washout_episodes():
    wash = G["wash"]
    dev_idx = G["dev_bars"].index
    elig = wash["eligible"].to_numpy(bool)
    elig_times = dev_idx[elig]
    episodes = []
    for t in elig_times:
        if episodes and (t - episodes[-1][-1]) <= pd.Timedelta(hours=24):
            episodes[-1].append(t)
        else:
            episodes.append([t])
    # HA 1h flips on warmup+dev bars (causal), sliced to dev
    ha = bf.heikin_ashi(G["warm"])
    green = (ha["ha_close"] > ha["ha_open"]).fillna(False)
    flip = (green & ~green.shift(1, fill_value=False))
    flip_dev = flip.reindex(dev_idx).fillna(False)
    flip_times = dev_idx[flip_dev.to_numpy(bool)]
    ep_info = []
    for bars in episodes:
        start, end = bars[0], bars[-1]
        in_span = flip_times[(flip_times >= start) & (flip_times <= end)]
        ep_info.append({
            "start": start, "end": end, "n_eligible_bars": len(bars),
            "span_hours": float((end - start) / pd.Timedelta(hours=1)),
            "first_flip": in_span[0] if len(in_span) else None,
            "eligible_bars": bars})
    return ep_info, elig_times


def _placebo_wep_task(seed):
    rng = np.random.default_rng(94000 + seed)
    times = [bars[int(rng.integers(0, len(bars)))]
             for bars in EP_MATCHED]
    sig = washout_signals(pd.DatetimeIndex(sorted(times)))
    cfg = replace(G["cfg"], allow_shorts=False, cooldown_hours=24.0,
                  force_close_end=True)
    trades, _ = Sim(G["dev_bars"], cfg).run(sig)
    return _placebo_summary(trades)


# ------------------------------------------------------------- screens
def conditioner_series():
    feats = G["feats"]
    # DVOL sliced < lockbox BEFORE any use
    dvol_raw = bd.load_dvol()
    dvol = dvol_raw[dvol_raw.index < G["lock"]]
    dev_dvol = dvol[(dvol.index >= "2018-01-01")]
    grid = pd.date_range(dev_dvol.index.min(), G["lock"]
                         - pd.Timedelta(hours=1), freq="h") \
        if len(dev_dvol) else pd.DatetimeIndex([])
    coverage = {
        "file": "data/book6/dvol_btc_1h_deribit.csv",
        "sliced_before_lockbox": str(G["lock"]),
        "first_dev": str(dev_dvol.index.min()) if len(dev_dvol) else None,
        "last_dev": str(dev_dvol.index.max()) if len(dev_dvol) else None,
        "n_dev_rows": int(len(dev_dvol)),
        "missing_hours_first_to_lockbox":
            int(len(grid) - len(dev_dvol)) if len(dev_dvol) else None,
        "note": "DVOL history begins 2021-03-24; pre-DVOL = NA, "
                "never backfilled"}
    dv = dvol["dvol"].reindex(G["warm"].index)
    dvol_pct_h = dv.rolling(4320, min_periods=720).rank(pct=True)
    dvol_pct = dvol_pct_h.reindex(
        feats.index - pd.Timedelta(hours=1)).to_numpy(float)
    return {"dvol_pct": dvol_pct,
            "rv24_pct": feats["rv24_pct"].to_numpy(float),
            "volume_regime_vol_z_how":
                feats["vol_z_how"].to_numpy(float)}, coverage


def _premium_table(df, cuts):
    terc = np.digitize(df["cond"].to_numpy(float), cuts)
    out = []
    for tc in range(3):
        m = terc == tc
        t = m & df["trend"].to_numpy(bool)
        out.append({
            "tercile": tc, "n_rows": int(m.sum()),
            "n_trend_on": int(t.sum()),
            "trend_drift_pct": float(df["fwd"].to_numpy()[t].mean() * 100)
            if t.sum() else None,
            "uncond_drift_pct": float(df["fwd"].to_numpy()[m].mean() * 100)
            if m.sum() else None,
            "premium_pp": float((df["fwd"].to_numpy()[t].mean()
                                 - df["fwd"].to_numpy()[m].mean()) * 100)
            if t.sum() and m.sum() else None})
    return out


def _direction(premiums):
    d = np.diff(premiums)
    if np.all(d > 0):
        return "increasing"
    if np.all(d < 0):
        return "decreasing"
    return "non_monotone"


def info_screens(cond):
    feats = G["feats"]
    close = feats["aux_close"]
    fwd = (close.shift(-24) / close - 1).to_numpy(float)
    d24 = feats["ema24_dist_atr"].to_numpy(float)
    d72 = feats["ema72_dist_atr"].to_numpy(float)
    trend = (d24 > 0) & (d72 > d24)
    times = feats.index
    mid = pd.Timestamp("2021-01-01") + (G["lock"]
                                        - pd.Timestamp("2021-01-01")) / 2
    screens = {}
    for si, (name, series) in enumerate(cond.items()):
        df = pd.DataFrame({"time": times, "cond": series, "fwd": fwd,
                           "trend": trend})
        df = df[(df.time >= "2021-01-01") & df.cond.notna()
                & df.fwd.notna()].reset_index(drop=True)
        cuts = np.quantile(df["cond"], [1 / 3, 2 / 3])
        full = _premium_table(df, cuts)
        h1 = _premium_table(df[df.time < mid], cuts)
        h2 = _premium_table(df[df.time >= mid], cuts)
        prem = [r["premium_pp"] for r in full]
        direction = _direction(prem)
        dir_h1 = _direction([r["premium_pp"] for r in h1])
        dir_h2 = _direction([r["premium_pp"] for r in h2])
        # JT two-sided permutation on trend-ON fwd drift by tercile
        tdf = df[df.trend]
        terc_t = np.digitize(tdf["cond"].to_numpy(float), cuts)
        groups = [tdf["fwd"].to_numpy(float)[terc_t == tc]
                  for tc in range(3)]
        jt_obs = _jt_stat(groups)
        ns = [len(g) for g in groups]
        jt_exp = sum(ns[a] * ns[b] for a in range(3)
                     for b in range(a + 1, 3)) / 2.0
        rng = np.random.default_rng(20261219 + si)
        vals = tdf["fwd"].to_numpy(float)
        # Exact fast JT (same statistic incl. 0.5 ties as _jt_stat,
        # asserted on observed labels): sort values once; per shuffled
        # labeling, JT from cumulative group counts over value blocks.
        order = np.argsort(vals, kind="stable")
        svals, slabels0 = vals[order], terc_t[order]
        block = np.zeros(len(vals), int)
        block[1:] = np.cumsum(svals[1:] != svals[:-1])
        block_start = np.searchsorted(block, np.arange(block[-1] + 1))
        prev_end = np.where(block_start > 0, block_start - 1, -1)

        def jt_fast(slabels):
            h = np.zeros((len(slabels), 3))
            h[np.arange(len(slabels)), slabels] = 1.0
            cum = np.cumsum(h, axis=0)
            block_tot = np.add.reduceat(h, block_start, axis=0)
            prev = np.where(prev_end[:, None] >= 0,
                            cum[np.maximum(prev_end, 0)], 0.0)
            prev_item = prev[block]
            same_item = block_tot[block]
            # for item in group b: sum_{a<b} prev[a] + 0.5*same[a]
            w_prev = np.column_stack([np.zeros(len(slabels)),
                                      prev_item[:, 0],
                                      prev_item[:, 0] + prev_item[:, 1]])
            w_same = np.column_stack([np.zeros(len(slabels)),
                                      same_item[:, 0],
                                      same_item[:, 0] + same_item[:, 1]])
            return float((w_prev[np.arange(len(slabels)), slabels]
                          + 0.5 * w_same[np.arange(len(slabels)),
                                         slabels]).sum())

        assert abs(jt_fast(slabels0) - jt_obs) < 1e-9
        labels = slabels0.copy()
        extreme = 0
        for _ in range(2000):
            rng.shuffle(labels)
            if abs(jt_fast(labels) - jt_exp) >= abs(jt_obs - jt_exp):
                extreme += 1
        jt_p = (1 + extreme) / 2001
        gate = {"monotone_full": direction != "non_monotone",
                "same_direction_both_halves":
                    direction != "non_monotone" and dir_h1 == direction
                and dir_h2 == direction,
                "jt_p_lt_0.10": bool(jt_p < 0.10)}
        screens[name] = {
            "n_rows_2021plus": int(len(df)),
            "n_trend_on_2021plus": int(len(tdf)),
            "row_span": [str(df.time.min()), str(df.time.max())],
            "tercile_cuts": [float(c) for c in cuts],
            "full": full, "half1": h1, "half2": h2,
            "half_split": str(mid),
            "direction_full": direction, "direction_half1": dir_h1,
            "direction_half2": dir_h2,
            "jt_stat": float(jt_obs), "jt_expected_null": float(jt_exp),
            "jt_p_two_sided_perm2000": float(jt_p),
            "worst_tercile": int(np.argmin(prem)),
            "gate": gate, "pass": bool(all(gate.values()))}
        _ts(f"screen {name}: prem={[round(p,3) for p in prem]} "
            f"dir={direction}/{dir_h1}/{dir_h2} jt_p={jt_p:.3f} "
            f"pass={screens[name]['pass']}")
    return screens


# ------------------------------------------------------------- diagnostics
def diagnostics(pooled_split_trades, base_path0, base_full):
    dd_paths = []
    for p in G["paths"]:
        frames = [pooled_split_trades[i] for i in p
                  if len(pooled_split_trades[i])]
        tr = pd.concat(frames).sort_values("decision_time")
        cum = np.concatenate([[0.0],
                              np.cumsum(tr["r_multiple"].to_numpy(float))])
        dd_paths.append(float(-(cum - np.maximum.accumulate(cum)).min()))
    p1 = pregate_p1()

    def by_year(tr):
        out = {}
        yrs = pd.to_datetime(tr["decision_time"]).dt.year
        for y in sorted(yrs.unique()):
            if y < 2021:
                continue
            r = tr.loc[yrs == y, "r_multiple"].to_numpy(float)
            out[str(int(y))] = {"n": int(len(r)),
                                "total_r": float(r.sum()),
                                "exp_r": float(r.mean())}
        return out

    dev_hours = float((G["dev_bars"].index[-1]
                       - G["dev_bars"].index[0])
                      / pd.Timedelta(hours=1)) + 1.0
    fee_r = (base_path0["fees"] / base_path0["risk_dollars"]).to_numpy(float)
    return {
        "D_R_cpcv_drawdown_r": {
            "definition": "max peak-to-trough of cumulative R, base "
                          "longs, per CPCV path (11), entry order",
            "path_dd_r": dd_paths,
            "median_r": float(np.median(dd_paths)),
            "p95_r": float(np.percentile(dd_paths, 95)),
            "max_r": float(np.max(dd_paths)),
            "note": "p95 of 11 paths is near the max by construction"},
        "yearly_trend_premium": {
            "definition": "batch3 P1: long trend-ON minus "
                          "unconditional mean 24-bar (144h) forward "
                          "drift, pp; 2026 partial to dev end",
            "by_year": p1["by_year"], "by_era": p1["by_era"]},
        "base_2021plus_by_year_path0": by_year(base_path0),
        "base_2021plus_by_year_full_dev": by_year(base_full),
        "time_in_market": {
            "path0_hold_hours": float(base_path0["hold_hours"].sum()),
            "dev_hours": dev_hours,
            "path0_pct": float(base_path0["hold_hours"].sum()
                               / dev_hours * 100),
            "full_dev_pct": float(base_full["hold_hours"].sum()
                                  / dev_hours * 100)},
        "fee_sensitivity": {
            "paper_fee_per_side": 0.0015,
            "venue_tiers": "unverified — not invented",
            "actual_fees_r_per_trade_path0_mean": float(fee_r.mean()),
            "actual_fees_r_per_trade_path0_median":
                float(np.median(fee_r)),
            "saving_r_per_trade_per_minus_0.05pct_side_analytic":
                float(fee_r.mean() * (0.0005 / 0.0015)),
            "converged_doc_approx_r_per_trade": 0.04,
            "note": "analytic, fills held fixed; fees scale ~linearly "
                    "with fee rate"}}


# ------------------------------------------------------------- main
def main() -> dict:
    load_all()
    cpcv_setup()
    washout_prep()
    _ts("data loaded")
    print("SPEC HASHES (pre-registered before evaluation):", flush=True)
    print(f"  W_ep (conditional): {config_hash(WEP_CONFIG)}", flush=True)
    print(f"  info rule template: {INFO_RULE}", flush=True)

    pooled_base, base_path0, split_trades = evaluate_cpcv(
        base_long_builder)
    cand = G["pools"]["base"]["cand"]
    long_idx = np.where(cand["side"].to_numpy() == 1)[0]
    base_full, _ = Sim(G["dev_bars"],
                       replace(G["cfg"], allow_shorts=False)).run(
                           cand_signals("base", long_idx))
    validation = validate_sim(base_path0, base_full)
    _ts(f"sanity OK base path0 {validation['base_path0']}")

    ledger_before = len(json.loads(LEDGER.read_text()))
    results = {"batch": "batch4", "date": "2026-12-19",
               "spec": "claude-round6-converged-2026-12-19.md + batch3.md",
               "dev": [str(G["feats"].index.min()),
                       str(G["feats"].index.max())],
               "lockbox_start": str(G["lock"]), "lockbox_read": False,
               "production_or_seated_changes": "none",
               "ledger_before": ledger_before,
               "validation": validation,
               "base_cpcv": {"median_exp_r":
                             pooled_base["median_expectancy_r"],
                             "paths_positive":
                             pooled_base["paths_positive"]},
               "trials": {}, "gated_off": {}}
    trials_run = []

    # ---- 1) W-ep count check
    ep_info, elig_times = washout_episodes()
    n_ep = len(ep_info)
    with_flip = [e for e in ep_info if e["first_flip"] is not None]
    results["wep_count_check"] = {
        "eligible_bars": int(len(elig_times)),
        "episodes_gap_le_24h": int(n_ep),
        "episodes_with_ha_flip_in_span": int(len(with_flip)),
        "episode_eligible_bars_median": float(np.median(
            [e["n_eligible_bars"] for e in ep_info])) if n_ep else None,
        "episode_span_hours_median": float(np.median(
            [e["span_hours"] for e in ep_info])) if n_ep else None,
        "episodes_by_year": {str(int(y)): int(n) for y, n in
                             pd.Series([e["start"].year
                                        for e in ep_info])
                             .value_counts().sort_index().items()},
        "gate_episodes_ge_30": bool(n_ep >= 30)}
    _ts(f"W-ep: eligible={len(elig_times)} episodes={n_ep} "
        f"with_flip={len(with_flip)}")

    pool = None
    if n_ep >= 30:
        global EP_MATCHED
        EP_MATCHED = [e["eligible_bars"] for e in with_flip]
        sig_times = pd.DatetimeIndex([e["first_flip"] for e in with_flip])
        cfg_w = replace(G["cfg"], allow_shorts=False,
                        cooldown_hours=24.0, force_close_end=True)
        trades, blocked = Sim(G["dev_bars"], cfg_w).run(
            washout_signals(sig_times))
        pool = mp.get_context("fork").Pool(4)
        draws = pool.map(_placebo_wep_task, range(1000))
        obs = _placebo_summary(trades)
        plac_exp = np.array([d["exp_r"] for d in draws], float)
        adj = float(obs["exp_r"] - np.nanmean(plac_exp)) \
            if obs["exp_r"] is not None else None
        p_tot = placebo_p(draws, obs["total_r"])
        rec = trial_record("W_ep_washout_episodes",
                           "batch4 W-ep washout episode HA-flip "
                           "1h long-only",
                           WEP_CONFIG, trades, base_path0,
                           boot_vs_base=False,
                           extra={"n_signals": int(len(sig_times)),
                                  "blocked": blocked,
                                  "placebo": {
                                      "draws": 1000,
                                      "matched_episodes":
                                          int(len(with_flip)),
                                      "placebo_exp_r_mean":
                                          float(np.nanmean(plac_exp)),
                                      "placebo_adj_exp_r": adj,
                                      "p_total_r": p_tot,
                                      "placebo_n_mean": float(np.mean(
                                          [d["n"] for d in draws]))}})
        st = rec["stats"]
        rec["bar"] = {
            "n_ge_30": bool(st["full"]["n"] >= 30),
            "placebo_adj_ge_0.10r": bool(adj is not None and adj >= 0.10),
            "placebo_p_lt_0.10": bool(p_tot < 0.10),
            "pfull_ge_0.80": bool(
                st["crown_posterior_full"]["p_positive"] is not None
                and st["crown_posterior_full"]["p_positive"] >= 0.80),
            "ex_top3_gt_0": bool(st["full"]["ex_top3_total_r"] > 0),
            "top_le_35pct": bool(st["full"]["top_share"] is not None
                                 and st["full"]["top_share"] <= 0.35)}
        rec["bar_pass"] = bool(all(rec["bar"].values()))
        rec["crown"] = crown_ruling(st, None, p_tot,
                                    paired_applicable=False)
        trials_run.append(("W_ep_washout_episodes", rec))
        _ts(f"W-ep trial n={st['full']['n']} exp={st['full']['exp_r']} "
            f"adj={adj} p={p_tot:.3f} bar={rec['bar_pass']}")
    else:
        results["gated_off"]["W_ep_washout_episodes"] = (
            f"episodes {n_ep} < 30: logged dataset only, no trial, "
            "no trade outcomes computed, no further rungs")

    # ---- 2) info screens (0 trials)
    cond, dvol_cov = conditioner_series()
    results["dvol_coverage"] = dvol_cov
    screens = info_screens(cond)
    results["info_screens"] = screens
    passing = [k for k, v in screens.items() if v["pass"]]
    results["info_screens_passing"] = passing

    if passing:
        order = ["dvol_pct", "rv24_pct", "volume_regime_vol_z_how"]
        chosen = min(passing,
                     key=lambda k: (screens[k]["jt_p_two_sided_perm2000"],
                                    order.index(k)))
        scr = screens[chosen]
        cuts, worst = scr["tercile_cuts"], scr["worst_tercile"]
        config = {"batch": "batch4", "trial": "info_skip_worst_tercile",
                  "conditioner": chosen, "rule": INFO_RULE,
                  "tercile_cuts": cuts, "worst_tercile": worst,
                  "screen_jt_p": scr["jt_p_two_sided_perm2000"],
                  "screen_premiums_pp": [r["premium_pp"]
                                         for r in scr["full"]],
                  "evaluation": "base longs CPCV 66/11 path0, "
                                "seated exits, risk 0.5%/R"}
        print(f"INFO TRIAL pre-registered before trade evaluation: "
              f"{chosen} worst={worst} cuts={cuts} "
              f"hash={config_hash(config)}", flush=True)
        series = cond[chosen]
        cand_times = cand["time"].tolist()
        cand_cond = series[[G["dec_pos"][t] for t in cand_times]]
        keep_counts = {"base_long_candidates": int(len(long_idx)),
                       "skipped_worst_tercile": 0, "kept_nan": 0}

        def builder(si, te):
            idx = []
            for ci in te:
                if int(cand["side"].iloc[ci]) != 1:
                    continue
                v = cand_cond[ci]
                if np.isnan(v):
                    idx.append(ci)
                elif int(np.digitize([v], cuts)[0]) == worst:
                    continue
                else:
                    idx.append(ci)
            return cand_signals("base", idx)

        for ci in long_idx:
            v = cand_cond[ci]
            if np.isnan(v):
                keep_counts["kept_nan"] += 1
            elif int(np.digitize([v], cuts)[0]) == worst:
                keep_counts["skipped_worst_tercile"] += 1
        pooled, path0, _ = evaluate_cpcv(builder)
        rec = trial_record("info_skip_worst_tercile",
                           f"batch4 info trial skip worst {chosen} "
                           "tercile on base longs",
                           config, path0, base_path0, pooled=pooled,
                           extra={"candidate_counts": keep_counts,
                                  "chosen_conditioner": chosen})
        st = rec["stats"]
        boot = rec["bootstrap_vs_base_path0"]["boot_share_gt0"]
        rec["bar"] = {
            "paired_boot_ge_0.90": bool(boot >= 0.90),
            "paired_d_2021_ge_0": bool(
                rec["paired_d_2021_r_per_base_trade"] is not None
                and rec["paired_d_2021_r_per_base_trade"] >= 0),
            "top_le_35pct": bool(st["full"]["top_share"] is not None
                                 and st["full"]["top_share"] <= 0.35)}
        rec["bar_pass"] = bool(all(rec["bar"].values()))
        rec["crown"] = crown_ruling(
            st, boot, scr["jt_p_two_sided_perm2000"])
        trials_run.append(("info_skip_worst_tercile", rec))
        _ts(f"info trial {chosen} n={st['full']['n']} "
            f"exp={st['full']['exp_r']} boot={boot:.3f} "
            f"bar={rec['bar_pass']}")
    else:
        results["gated_off"]["info_skip_worst_tercile"] = (
            "no info screen passed monotone+halves+JT gate: 0 trials")

    if pool is not None:
        pool.close(); pool.join()

    # ---- 3) diagnostics (0 trials)
    results["diagnostics"] = diagnostics(split_trades, base_path0,
                                         base_full)
    _ts(f"D_R median={results['diagnostics']['D_R_cpcv_drawdown_r']['median_r']:.2f} "
        f"p95={results['diagnostics']['D_R_cpcv_drawdown_r']['p95_r']:.2f}")

    # ---- ledger append (idempotent by config hash)
    results["trials"] = {k: v for k, v in trials_run}
    results["trials_run_order"] = [k for k, _ in trials_run]
    ledger = json.loads(LEDGER.read_text())
    existing = {e.get("config_hash") for e in ledger}
    appended, next_id = [], max(e["trial_id"] for e in ledger) + 1
    for key, rec in trials_run:
        if rec["config_hash"] in existing:
            appended.append({"key": key, "skipped_existing_hash": True})
            continue
        st = rec["stats"]
        ledger.append({
            "trial_id": next_id,
            "ts_utc": datetime.now(timezone.utc).isoformat(),
            "description": rec["description"], "config": rec["config"],
            "config_hash": rec["config_hash"],
            "metrics": {
                "n": st["full"]["n"], "total_r": st["full"]["total_r"],
                "exp_r": st["full"]["exp_r"],
                "n2021": st["from2021"]["n"],
                "exp2021_r": st["from2021"]["exp_r"],
                "total2021_r": st["from2021"]["total_r"],
                "crown_p2021": st["crown_posterior_2021"]["p_positive"],
                "crown_pfull": st["crown_posterior_full"]["p_positive"],
                "top_share": st["full"]["top_share"],
                "ex_top3_total_r": st["full"]["ex_top3_total_r"],
                "bar_pass": rec["bar_pass"], "bar": rec["bar"],
                "crown_eligible": rec["crown"]["crown_eligible"],
                "bootstrap_vs_base_share_gt0": (
                    rec["bootstrap_vs_base_path0"]["boot_share_gt0"]
                    if rec["bootstrap_vs_base_path0"] else None),
                "cpcv_median_exp_r": (rec["cpcv"]["median_exp_r"]
                                      if rec["cpcv"] else None)}})
        appended.append({"key": key, "trial_id": next_id})
        next_id += 1
    LEDGER.write_text(json.dumps(ledger, indent=1))
    results["ledger"] = {"before": ledger_before, "appended": appended,
                         "after": len(ledger),
                         "max_trial_id": max(e["trial_id"] for e in ledger)}
    (OUT_DIR / "batch4.json").write_text(
        json.dumps(results, indent=1, default=str))
    (OUT_DIR / "batch4.md").write_text(render_md(results))
    _ts(f"done ledger {results['ledger']}")
    return results


def _f(x, nd=3):
    return "NA" if x is None else f"{x:+.{nd}f}"


def render_md(r: dict) -> str:
    w = r["wep_count_check"]
    d = r["diagnostics"]
    lines = [
        "# Book #6 batch 4 — Claude round 6 converged",
        "",
        "2026-12-19. Dev 2018-01-01..2026-06-18, lockbox unread, no "
        "seat/production change. Specs pre-registered in "
        "challenger4.py docstring before evaluation.",
        "",
        f"Sanity: base path0 n={r['validation']['base_path0']['n']} "
        f"total {_f(r['validation']['base_path0']['total_r'],2)}R, "
        f"2021+ n={r['validation']['base_path0']['n2021']} exp "
        f"{_f(r['validation']['base_path0']['exp2021'])}R "
        "(batch-2/3 headline reproduced; sim exact vs backtester).",
        "",
        "## 1) W-ep washout episodes",
        "",
        f"- Eligible bars {w['eligible_bars']}, episodes (gaps<=24h "
        f"merged) **{w['episodes_gap_le_24h']}**, with HA flip in span "
        f"{w['episodes_with_ha_flip_in_span']}; median episode "
        f"{w['episode_eligible_bars_median']} eligible bars / "
        f"{w['episode_span_hours_median']}h span; by year "
        f"{w['episodes_by_year']}.",
    ]
    if "W_ep_washout_episodes" in r["trials"]:
        t = r["trials"]["W_ep_washout_episodes"]
        st, pl = t["stats"], t["placebo"]
        lines.append(
            f"- Trial run (1 ledger): signals {t['n_signals']}, "
            f"executed n={st['full']['n']} total "
            f"{_f(st['full']['total_r'],2)}R exp "
            f"{_f(st['full']['exp_r'])}R, 2021+ n="
            f"{st['from2021']['n']} exp {_f(st['from2021']['exp_r'])}R; "
            f"placebo-adj {_f(pl['placebo_adj_exp_r'])}R p="
            f"{pl['p_total_r']:.3f}; Pfull="
            f"{st['crown_posterior_full']['p_positive']:.3f}, top="
            + (f"{st['full']['top_share']*100:.1f}%"
               if st['full']['top_share'] is not None
               else "NA (total negative)")
            + f", ex-top3 "
            f"{_f(st['full']['ex_top3_total_r'],2)}R; bar "
            f"{'PASS' if t['bar_pass'] else 'FAIL'} {t['bar']}; crown "
            f"{t['crown']['crown_eligible']} (recorder leg unmet).")
    else:
        lines.append(f"- {r['gated_off']['W_ep_washout_episodes']}.")
    lines += ["", "## 2) Info screens (0 trials unless gate passes)", "",
              f"DVOL coverage (dev-sliced): {r['dvol_coverage']}", ""]
    for name, s in r["info_screens"].items():
        prem = [round(x["premium_pp"], 3) for x in s["full"]]
        lines.append(
            f"- **{name}**: rows2021+ {s['n_rows_2021plus']} "
            f"(trend-ON {s['n_trend_on_2021plus']}), cuts "
            f"{[round(c,4) for c in s['tercile_cuts']]}, tercile "
            f"premiums pp {prem}, direction {s['direction_full']}/"
            f"{s['direction_half1']}/{s['direction_half2']}, JT "
            f"p={s['jt_p_two_sided_perm2000']:.3f}, worst tercile "
            f"{s['worst_tercile']}, gate {s['gate']} -> "
            f"{'PASS' if s['pass'] else 'fail'}.")
    if "info_skip_worst_tercile" in r["trials"]:
        t = r["trials"]["info_skip_worst_tercile"]
        st = t["stats"]
        lines.append(
            f"- Trial run (1 ledger): skip worst {t['chosen_conditioner']} "
            f"tercile; candidates {t['candidate_counts']}; path0 "
            f"n={st['full']['n']} total {_f(st['full']['total_r'],2)}R "
            f"exp {_f(st['full']['exp_r'])}R, 2021+ n="
            f"{st['from2021']['n']} exp {_f(st['from2021']['exp_r'])}R; "
            f"boot={t['bootstrap_vs_base_path0']['boot_share_gt0']:.3f}, "
            f"paired d2021={_f(t['paired_d_2021_r_per_base_trade'])}R, "
            f"CPCV median exp {_f(t['cpcv']['median_exp_r'])}R "
            f"({t['cpcv']['paths_positive']}/11 paths +); bar "
            f"{'PASS' if t['bar_pass'] else 'FAIL'} {t['bar']}; crown "
            f"{t['crown']['crown_eligible']} (recorder leg unmet).")
    else:
        lines.append(f"- {r['gated_off']['info_skip_worst_tercile']}.")
    dd = d["D_R_cpcv_drawdown_r"]
    lines += ["", "## 3) Claude diagnostics (0 trials)", "",
              f"- **D_R CPCV drawdown**: median {dd['median_r']:.2f}R, "
              f"p95 {dd['p95_r']:.2f}R, max {dd['max_r']:.2f}R; paths "
              f"{[round(x,2) for x in dd['path_dd_r']]}.",
              "- **Yearly trend premium pp** (trend-ON minus uncond "
              "24-bar drift): " + ", ".join(
                  f"{y} {v['trend_minus_uncond_pp']:+.2f}"
                  for y, v in d["yearly_trend_premium"]["by_year"]
                  .items()) + ".",
              "- **Base 2021+ by year (path0)**: " + ", ".join(
                  f"{y} n={v['n']} {_f(v['total_r'],2)}R "
                  f"exp {_f(v['exp_r'])}R"
                  for y, v in d["base_2021plus_by_year_path0"]
                  .items()) + ".",
              f"- **Time in market**: path0 "
              f"{d['time_in_market']['path0_pct']:.1f}% "
              f"({d['time_in_market']['path0_hold_hours']:.0f}h / "
              f"{d['time_in_market']['dev_hours']:.0f}h dev); "
              f"full-dev {d['time_in_market']['full_dev_pct']:.1f}%.",
              f"- **Fees**: paper 0.15%/side assumed; venue tiers "
              f"unverified, not invented. Actual path0 fees "
              f"{d['fee_sensitivity']['actual_fees_r_per_trade_path0_mean']:.3f}R/trade; "
              f"analytic saving per -0.05%/side "
              f"{_f(d['fee_sensitivity']['saving_r_per_trade_per_minus_0.05pct_side_analytic'])}R/trade "
              f"(converged approx +0.04R).",
              "",
              f"Ledger: {r['ledger']['before']} -> "
              f"{r['ledger']['after']} ({r['ledger']['appended']}). "
              "No seat change. Full numbers: batch4.json. Code: "
              "src/book6/challenger4.py.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()

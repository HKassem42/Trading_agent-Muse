"""Book #6 stage 3: no-ML baseline (candidate A primary rule alone).

Runs the pre-declared mirrored trend rule (book6.rule) through the
stage-2 harness on dev data only (2018-01-01 .. lockbox_start; the
lockbox is sliced off before any computation and never read).
Features get a causal 2017 warmup year so 2018 rows are not NaN-starved;
decisions/trades start 2018-01-01.

Evaluation batches (each recorded in data/book6/trial_ledger.json —
a "trial" is a configuration evaluation; CPCV splits / placebo draws
inside a batch are its sub-runs, counted in the entry):
  1. base full-dev backtest (fee 0.15%/side)
  2. CPCV: 66 splits (decisions masked to each split's 2 test groups)
     reassembled into 11 paths; path expectancy = pooled mean R/trade
  3. expanding-window walk-forward: quarterly test folds 2020Q1..,
     train window expanding from 2018 (the rule fits nothing; folds
     are sequential OOS segments, the shape stage 4 will refit in)
  4. cost stress 0.20% and 0.30%/side
  5. plateau: +/-20% one-at-a-time rule-parameter neighbors
  6. CSCV PBO over {base + 4 neighbors} x 12 groups (total R/group)
  7. random-entry placebo: 200 seeded permutations of the candidate
     sides (same counts/mix), identical exits/fees

G1 gate (pre-declared): median path expectancy > 0, >= 8/11 paths
positive, PBO <= 0.20, deflated Sharpe >= 0.95.

Run: PYTHONPATH=src .venv/bin/python -m book6.stage3
Writes data/book6/stage3_results.json. No production code touched.
"""
from __future__ import annotations

import itertools
import json
import math
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from book6 import backtester as bt
from book6 import cpcv, data as bd, features as bf, rule
from book6.config import DESIGN_START, Book6Config

ROOT = Path(__file__).resolve().parents[2]
LEDGER_PATH = ROOT / "data" / "book6" / "trial_ledger.json"
RESULTS_PATH = ROOT / "data" / "book6" / "stage3_results.json"
WARMUP_START = "2017-01-01"
N_PLACEBO = 200


# ------------------------------------------------------------ pure helpers
def summarize_trades(trades: pd.DataFrame) -> dict:
    if trades is None or len(trades) == 0:
        return {"n_trades": 0, "expectancy_r": None, "total_r": 0.0,
                "win_rate": None, "net_pnl": 0.0,
                "long_n": 0, "long_expectancy_r": None,
                "short_n": 0, "short_expectancy_r": None}
    r = trades["r_multiple"]
    out = {"n_trades": int(len(trades)),
           "expectancy_r": float(r.mean()), "total_r": float(r.sum()),
           "win_rate": float((trades["net_pnl"] > 0).mean()),
           "net_pnl": float(trades["net_pnl"].sum())}
    for s, name in ((1, "long"), (-1, "short")):
        sub = trades[trades["side"] == s]
        out[f"{name}_n"] = int(len(sub))
        out[f"{name}_expectancy_r"] = float(sub["r_multiple"].mean()) \
            if len(sub) else None
        out[f"{name}_total_r"] = float(sub["r_multiple"].sum())
    return out


def pool_paths(paths: list[list[pd.DataFrame]]) -> dict:
    """Each path = list of per-split trade frames; pool trades."""
    exps, ns, totals = [], [], []
    for splits in paths:
        frames = [t for t in splits if t is not None and len(t)]
        pooled = pd.concat(frames) if frames else pd.DataFrame(
            columns=["r_multiple", "side", "net_pnl"])
        s = summarize_trades(pooled)
        exps.append(s["expectancy_r"])
        ns.append(s["n_trades"])
        totals.append(s["total_r"])
    valid = [e for e in exps if e is not None]
    return {"path_expectancy_r": exps, "path_n_trades": ns,
            "path_total_r": totals, "n_paths": len(paths),
            "median_expectancy_r": float(np.median(valid)) if valid else None,
            "paths_positive": int(sum(1 for e in valid if e > 0))}


def cscv_pbo(matrix: np.ndarray) -> dict:
    """Probability of backtest overfitting (Bailey et al. CSCV):
    matrix[config, group] performance. For every half/half group
    split, take the in-sample-best config and rank it out-of-sample;
    PBO = share of splits where it ranks in the bottom half."""
    m = np.asarray(matrix, float)
    n_cfg, n_grp = m.shape
    half = n_grp // 2
    logits, below = [], 0
    combos = list(itertools.combinations(range(n_grp), half))
    for is_idx in combos:
        oos_idx = [g for g in range(n_grp) if g not in is_idx]
        is_perf = m[:, list(is_idx)].sum(axis=1)
        oos_perf = m[:, oos_idx].sum(axis=1)
        best = int(np.argmax(is_perf))
        rank = int((oos_perf < oos_perf[best]).sum()) + 1  # 1..n_cfg
        omega = rank / (n_cfg + 1)
        logits.append(math.log(omega / (1 - omega)))
        below += int(rank <= n_cfg / 2)
    return {"pbo": below / len(combos), "n_combinations": len(combos),
            "n_configs": n_cfg, "mean_logit": float(np.mean(logits))}


def year_by_year(trades: pd.DataFrame) -> dict:
    out = {}
    if trades is None or len(trades) == 0:
        return out
    years = pd.to_datetime(trades["decision_time"]).dt.year
    for y, sub in trades.groupby(years):
        out[str(int(y))] = summarize_trades(sub)
    return out


# ------------------------------------------------------------------- runner
def _masked(signals: pd.DataFrame, keep_positions) -> pd.DataFrame:
    out = signals.copy()
    mask = np.zeros(len(out), bool)
    mask[np.asarray(list(keep_positions), dtype=int)] = True
    out.loc[~mask, "side"] = 0
    return out


def _run(bars, signals, aux, cfg):
    return bt.run_backtest(bars, signals, cfg, aux=aux)


def main() -> dict:
    manifest = json.loads((ROOT / "data" / "book6" / "manifest.json")
                          .read_text())
    lockbox_start = pd.Timestamp(manifest["lockbox_start"])
    bars_all = bd.load_bars()
    # lockbox sliced off BEFORE any computation; never inspected
    dev_bars, _lockbox = bd.lockbox_split(
        bars_all[bars_all.index >= DESIGN_START], lockbox_start)
    warm_bars, _ = bd.lockbox_split(
        bars_all[bars_all.index >= WARMUP_START], lockbox_start)
    del bars_all, _lockbox
    feats_all = bf.build_features(warm_bars, dvol=bd.load_dvol())
    # decision AT lockbox_start would fill on a lockbox bar: excluded
    feats = feats_all[(feats_all.index >= DESIGN_START)
                      & (feats_all.index < lockbox_start)]
    assert feats.index.max() < lockbox_start
    assert dev_bars.index.max() < lockbox_start
    aux = bt.aux_from_features(feats)
    cfg = Book6Config()
    params = rule.RuleParams()
    signals = rule.trend_signals(feats, params)
    ledger = cpcv.TrialLedger(LEDGER_PATH)
    base_config = {"rule": asdict(params), "fee": cfg.fee,
                   "dev": [str(feats.index.min()), str(feats.index.max())],
                   "lockbox_start": str(lockbox_start),
                   "warmup_start": WARMUP_START}
    results: dict = {"base_config": base_config,
                     "decision_bars": int(len(feats)),
                     "candidates": {
                         "long": int((signals["side"] == 1).sum()),
                         "short": int((signals["side"] == -1).sum()),
                         "flat_share": float((signals["side"] == 0).mean())}}

    # 1. base full-dev
    res = _run(dev_bars, signals, aux, cfg)
    base = summarize_trades(res.trades)
    months = (lockbox_start - pd.Timestamp(DESIGN_START)).days / 30.4375
    rt = res.stats["rt_per_month"]
    base.update({
        "final_equity": res.stats["final_equity"],
        "max_drawdown": res.stats["max_drawdown"],
        "fees_total": res.stats["fees_total"],
        "median_hold_hours": float(res.trades["hold_hours"].median())
        if len(res.trades) else None,
        "exit_reasons": res.trades["exit_reason"].value_counts()
        .to_dict() if len(res.trades) else {},
        "blocked": res.blocked,
        "rt_per_month_avg": res.stats["n_trades"] / months,
        "rt_per_month_max": int(max(rt.values())) if rt else 0,
        "rt_over_target_months": res.stats["rt_over_target_months"],
        "open_position_at_end": bool(res.open_position),
        "year_by_year": year_by_year(res.trades),
    })
    eq_ret = res.equity.pct_change().dropna()
    base["sharpe_ann_hourly_equity"] = float(
        eq_ret.mean() / eq_ret.std(ddof=1) * math.sqrt(24 * 365)) \
        if eq_ret.std(ddof=1) > 0 else None
    results["base"] = base
    ledger.record("stage3 base rule-only full-dev", base_config,
                  {k: base[k] for k in ("n_trades", "expectancy_r",
                                        "total_r", "win_rate",
                                        "final_equity")})
    print("base done", base["n_trades"], base["expectancy_r"], flush=True)

    # 2. CPCV 66 splits -> 11 paths
    n = len(feats)
    splits = cpcv.cpcv_splits(n)
    split_trades = []
    for s in splits:
        r = _run(dev_bars, _masked(signals, s.test_idx), aux, cfg)
        split_trades.append(r.trades)
    paths_idx = cpcv.cpcv_paths()
    pooled = pool_paths([[split_trades[i] for i in path]
                         for path in paths_idx])
    # per-group base performance (for the record; PBO uses own runs)
    results["cpcv"] = pooled
    ledger.record("stage3 CPCV 66 splits 11 paths (rule, no fit)",
                  {**base_config, "sub_runs": 66, "purge": 20,
                   "embargo": 28},
                  {"median_expectancy_r": pooled["median_expectancy_r"],
                   "paths_positive": pooled["paths_positive"],
                   "path_expectancy_r": pooled["path_expectancy_r"]})
    print("cpcv done", pooled["median_expectancy_r"],
          pooled["paths_positive"], flush=True)

    # 3. expanding-window walk-forward, quarterly test folds from 2020Q1
    folds = []
    q = pd.Timestamp("2020-01-01")
    while q < lockbox_start:
        q_end = min(q + pd.DateOffset(months=3), lockbox_start)
        keep = np.where((feats.index >= q) & (feats.index < q_end))[0]
        r = _run(dev_bars, _masked(signals, keep), aux, cfg)
        folds.append({"fold": f"{q.year}Q{q.quarter}",
                      "train_start": DESIGN_START,
                      "test": [str(q.date()), str(q_end.date())],
                      **summarize_trades(r.trades)})
        q = q + pd.DateOffset(months=3)
    wf_trades_n = sum(f["n_trades"] for f in folds)
    wf_total_r = sum(f["total_r"] for f in folds)
    results["walk_forward"] = {
        "folds": folds, "n_folds": len(folds),
        "folds_positive": int(sum(1 for f in folds
                                  if (f["expectancy_r"] or 0) > 0)),
        "pooled_expectancy_r": wf_total_r / wf_trades_n
        if wf_trades_n else None, "pooled_n_trades": wf_trades_n}
    ledger.record("stage3 expanding WF quarterly folds 2020Q1+",
                  {**base_config, "sub_runs": len(folds)},
                  {"pooled_expectancy_r":
                   results["walk_forward"]["pooled_expectancy_r"],
                   "folds_positive":
                   results["walk_forward"]["folds_positive"],
                   "n_folds": len(folds)})
    print("wf done", results["walk_forward"]["pooled_expectancy_r"],
          flush=True)

    # 4. cost stress
    stress = {}
    for fee in (0.002, 0.003):
        r = _run(dev_bars, signals, aux, replace(cfg, fee=fee))
        stress[str(fee)] = summarize_trades(r.trades)
        stress[str(fee)]["final_equity"] = r.stats["final_equity"]
        ledger.record(f"stage3 cost stress fee={fee}/side",
                      {**base_config, "fee": fee},
                      {k: stress[str(fee)][k] for k in
                       ("n_trades", "expectancy_r", "total_r")})
    results["cost_stress"] = stress
    print("cost done", flush=True)

    # 5. plateau neighbors (full-dev) + 6. CSCV PBO matrix (per-group)
    neighbors = rule.plateau_neighbors(params, frac=0.20)
    plateau, config_signals = {}, {"base": signals}
    for name, p in neighbors.items():
        sig = rule.trend_signals(feats, p)
        config_signals[name] = sig
        r = _run(dev_bars, sig, aux, cfg)
        plateau[name] = summarize_trades(r.trades)
        rr = r.trades["r_multiple"].to_numpy(float)
        plateau[name]["sr_per_trade"] = float(rr.mean() / rr.std(ddof=1)) \
            if len(rr) > 1 and rr.std(ddof=1) > 0 else 0.0
        ledger.record(f"stage3 plateau {name}",
                      {**base_config, "rule": asdict(p)},
                      {k: plateau[name][k] for k in
                       ("n_trades", "expectancy_r", "total_r")})
    base_exp = base["expectancy_r"]
    if base_exp is not None and base_exp > 0:
        score = float(np.mean([plateau[k]["expectancy_r"] >= 0.5 * base_exp
                               for k in plateau]))
    else:
        score = float(np.mean([(plateau[k]["expectancy_r"] or -9) >=
                               (base_exp or 0) for k in plateau]))
    results["plateau"] = {"neighbors": plateau, "plateau_score": score}
    print("plateau done", score, flush=True)

    groups = cpcv.make_groups(n, 12)
    matrix, config_names = [], list(config_signals)
    for name in config_names:
        row = []
        for g in groups:
            r = _run(dev_bars, _masked(config_signals[name], g), aux, cfg)
            row.append(float(r.trades["r_multiple"].sum())
                       if len(r.trades) else 0.0)
        matrix.append(row)
    pbo = cscv_pbo(np.array(matrix))
    results["pbo"] = {**pbo, "configs": config_names,
                      "group_total_r_matrix": matrix,
                      "note": "configs = base + 4 plateau neighbors; "
                              "measures parameter-selection overfit only"}
    ledger.record("stage3 CSCV PBO base+neighbors x 12 groups",
                  {**base_config, "sub_runs": 5 * 12,
                   "configs": config_names},
                  {"pbo": pbo["pbo"]})
    print("pbo done", pbo["pbo"], flush=True)

    # 7. random-entry placebo
    placebo = []
    for seed in range(N_PLACEBO):
        r = _run(dev_bars, rule.placebo_signals(signals, seed), aux, cfg)
        s = summarize_trades(r.trades)
        placebo.append({"seed": seed, "n_trades": s["n_trades"],
                        "expectancy_r": s["expectancy_r"],
                        "total_r": s["total_r"]})
    p_exp = np.array([p["expectancy_r"] for p in placebo
                      if p["expectancy_r"] is not None])
    p_tot = np.array([p["total_r"] for p in placebo])
    results["placebo"] = {
        "n_draws": N_PLACEBO,
        "expectancy_r_mean": float(p_exp.mean()),
        "expectancy_r_p95": float(np.percentile(p_exp, 95)),
        "total_r_mean": float(p_tot.mean()),
        "total_r_p95": float(np.percentile(p_tot, 95)),
        "n_trades_median": float(np.median([p["n_trades"]
                                            for p in placebo])),
        "p_value_expectancy": float(
            (1 + int((p_exp >= base_exp).sum())) / (len(p_exp) + 1)),
        "p_value_total_r": float(
            (1 + int((p_tot >= base["total_r"]).sum())) / (N_PLACEBO + 1)),
        "draws": placebo}
    ledger.record("stage3 random-entry placebo 200 draws",
                  {**base_config, "sub_runs": N_PLACEBO,
                   "seeds": [0, N_PLACEBO - 1]},
                  {"p_value_expectancy":
                   results["placebo"]["p_value_expectancy"],
                   "expectancy_r_mean":
                   results["placebo"]["expectancy_r_mean"]})
    print("placebo done", results["placebo"]["p_value_expectancy"],
          flush=True)

    # G1 + deflated Sharpe (analysis of recorded runs, not a new trial;
    # n_trials = final ledger count, conservative)
    r_mult = res.trades["r_multiple"].to_numpy(float)
    sr_trade = float(r_mult.mean() / r_mult.std(ddof=1)) \
        if len(r_mult) > 1 and r_mult.std(ddof=1) > 0 else 0.0
    # sr_var: variance of per-trade Sharpe across config trials
    # (base + 4 plateau neighbors, captured during their runs)
    cfg_srs = [sr_trade] + [plateau[k]["sr_per_trade"] for k in neighbors]
    sr_var = float(np.var(cfg_srs, ddof=1))
    n_trials = ledger.count()
    dsr = cpcv.deflated_sharpe(
        sr_trade, n_obs=len(r_mult), n_trials=n_trials, sr_var=sr_var,
        skew=float(pd.Series(r_mult).skew()),
        kurtosis=float(pd.Series(r_mult).kurt() + 3))
    g1 = {"median_expectancy_r_gt_0": bool(
              pooled["median_expectancy_r"] is not None
              and pooled["median_expectancy_r"] > 0),
          "paths_positive_ge_8": bool(pooled["paths_positive"] >= 8),
          "pbo_le_0.20": bool(pbo["pbo"] <= 0.20),
          "dsr_ge_0.95": bool(dsr >= 0.95)}
    results["deflated_sharpe"] = {
        "dsr": dsr, "sr_per_trade": sr_trade, "n_obs_trades": len(r_mult),
        "n_trials_ledger": n_trials, "sr_var": sr_var,
        "sr_var_note": "variance of per-trade Sharpe across the 5 "
                       "config trials (base + plateau neighbors)",
        "config_sr_per_trade": cfg_srs}
    results["g1"] = {**g1, "pass": bool(all(g1.values()))}
    results["ledger_trials_total"] = n_trials
    RESULTS_PATH.write_text(json.dumps(results, indent=1, default=str))
    print(json.dumps({"base": {k: base[k] for k in
                               ("n_trades", "expectancy_r", "total_r",
                                "win_rate", "final_equity")},
                      "cpcv_median": pooled["median_expectancy_r"],
                      "paths_positive": pooled["paths_positive"],
                      "pbo": pbo["pbo"], "dsr": dsr, "g1": results["g1"],
                      "ledger": n_trials}, indent=1))
    return results


if __name__ == "__main__":
    main()

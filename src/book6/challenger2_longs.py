"""Book #6 batch 2 LONGS + week-1 measurement — PRE-REGISTERED
2026-12-19 (Kass approved; Claude round 4 converged +
improvement-program-muse.md). Definitions frozen in this docstring
BEFORE any batch-2 evaluation was run. No production/seated changes.
Lockbox from 2026-06-19 sliced off before any computation, never
read. Dev = 2018-01-01 .. 2026-06-18 18:00 decision rows.

Assigned trial ids (coordinator): longs 36-41. NOTE: the on-disk
trial ledger already contains batch-1 trials 36-39 (orthogonal /
loosen), so this script does NOT append to trial_ledger.json; it
returns ledger entries under the assigned ids for the coordinator
to renumber/append.

Common evaluation (same as batch 1): CPCV 66 splits (12 groups,
k=2, purge 20 / embargo 28 decision bars), 11 paths, per-split
backtests pooled into paths, path 0 = pre-declared diagnostics
path, long-only execution, fees 0.15%/side, seated exit policy.
Regression meta (trials 38/39): batch-1 regression spec (clip R
[-2,+4], Ridge(alpha=1)+ExtraTreesRegressor(80, leaf=10, sqrt),
5-seed bag, uniqueness weights, X_base 28 features), refit per
split on that split's train candidates (long+short, loose pool),
label-overlap drop included.

THE SIX TRIALS (frozen):
36 ungated long pool, base rule (donch>=0.80, er72>=0.30): every
   long candidate in test groups executed, no meta.
37 ungated long pool, loose rule (donch>=0.80, er72>=0.24).
38 regression meta on loose pool, SIZING TILT: every loose long
   candidate executed; size multiplier m = 0.75 + 0.5*S where
   S = percentile rank of the candidate's predicted R within the
   split's inner-OOF predicted-R distribution (train only),
   S = (#{oof<pred} + 0.5*#{oof==pred}) / n_oof. Implemented by
   scaling the executed trade's r_multiple/net_pnl by m: exact
   because qty/tranche notional scale with m, fill prices and
   blocking (in-position/cooldown/breaker/rt-cap) are invariant
   to m>0, and r_multiple's denominator (risk dollars) is the
   unscaled unit — EXCEPT the 75% exposure cap on pyramid adds,
   which can bind only when 3 tranches * m*0.5%/r_frac > 75%
   (r_frac < 0.02*m); potential-binding trades are counted and
   reported.
39 regression meta on loose pool, SKIP BOTTOM 30%: execute loose
   long candidates with pred > 30th percentile of split inner-OOF
   pred (strict >; no extra hurdle — the spec is the skip).
40 pullback_timing on loose pool, frozen batch-1 spec, ungated:
   reference = aux_close at decision T; first of the 6 closed 1h
   bars T..T+5h closing >=0.25R below reference triggers entry at
   next bar open; none -> skipped. Aux (sigma/ATR) from T.
   Decomposition (candidate level, loose long candidates):
   skipped candidates' immediate-entry label expectancy; taken
   candidates' paired timed-vs-immediate candidate-trade R;
   fill improvement (open_T - open_timed)/open_T / r_frac (R);
   stop-distance change (r_frac frozen from T, so % stop distance
   is unchanged by construction; price-level distance reported).
   Plus executed-level: ungated-loose path-0 trades whose decision
   was timing-skipped.
41 bull-gated longs: ungated base long pool, execute only when
   aux_close (close of bar T-1h) > 200d SMA, SMA = mean of the
   4800 hourly closes ending at T-1h (causal, warmup from 2017).

Statistics per trial (frozen):
- CPCV median/mean path expectancy, paths positive, path n/total R.
- Path-0 n, total R, expectancy, turnover/month, max trade share
  of total R (None if total<=0), ex-top-trade expectancy/total,
  ex-top-3 expectancy.
- 2021+ slice (path-0, decision_time >= 2021-01-01): n, total R,
  expectancy.
- Posterior P(edge>0): prior N(0, 0.15^2), likelihood from path-0
  trades (mean, SE=sd/sqrt(n), sd ddof=1), conjugate normal.
  Reported for full sample and 2021+ slice. Gates (Claude round 4):
  P2021 >= 0.60 and Pfull >= 0.90.
- Paired block-bootstrap by calendar year vs the variant's own
  ungated pool (38/39/40 vs 37 loose; 41 vs 36 base; 37 vs 36;
  36 is itself a control, no bootstrap): per-year total-R
  difference on path-0 trades (years 2018-2026, 2026 partial),
  resample years with replacement, B=20000, seed 20261219.
  Report observed total diff, bootstrap share >0, 95% percentile
  CI of the resampled total diff, per-year table. 9 year-blocks:
  crude by construction, reported as such.

Week-1 measurement (0 trials, descriptive only):
- Is +40.91R long-only? (trial 8 plateau er72-20%: both-side
  full-dev single backtest; side split + long-only reruns of the
  same configs as trials 36/37/1/16 — same configs, measurement
  assembly only, no new config evaluated.)
- Ungated comparisons: candidate counts, candidate-label mean R
  by side/pool, full-dev single-backtest totals.
- Pool n behind the batch-1 regression IC (~0.08): per-split
  train candidate n (base pool) + uniqueness-weight ESS; loose
  pool train n / ESS / inner-OOF rank IC from trials 38/39 fits.
- Early/late counts (descriptive, candidate level, long
  candidates, base+loose): ext = ema72_dist_atr; donch_age =
  consecutive prior decision rows with donchian72_pos>=0.80
  (0 = first row of run); er_slope4 = er72 - er72 4 rows ago.
  LATE if ext>=4 or er_slope4<-0.10; else EARLY if donch_age<=4
  and ext<=2; else MID. Counts + candidate-label mean R.
- Bull-gate ON fraction / episodes over dev decision rows.

Run: PYTHONPATH=src .venv/bin/python -m book6.challenger2_longs
Writes goals/.../hidden_files/next-model-design/batch2-longs.json
and .md. Does NOT touch trial_ledger.json or production.
"""
from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
import pickle
import time
T0=time.time()
def _ts(msg): print(f'[{time.time()-T0:7.1f}s] {msg}', flush=True)
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from book6 import backtester as bt
from book6 import cpcv, data as bd, features as bf, meta, rule
from book6.challenger1 import pullback_entry_time
from book6.config import DESIGN_START, FEATURES_CORE, FEATURES_GATED, Book6Config
from book6.stage3 import pool_paths, summarize_trades
from book6.stage4 import _test_candidates, _train_candidates

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = (ROOT / "goals" / "tradingagent-muse-learning-trading-bot"
           / "hidden_files" / "next-model-design")
# ROOT is trading-agent-muse/; goals live one level up in workspace/
if not OUT_DIR.exists():
    OUT_DIR = (ROOT.parent / "goals"
               / "tradingagent-muse-learning-trading-bot"
               / "hidden_files" / "next-model-design")
WARMUP_START = "2017-01-01"
LABEL_HORIZON_DAYS = 60
PRIOR_SD = 0.15
BOOT_B = 20000
BOOT_SEED = 20261219
_NORM = NormalDist()

G: dict = {}
CACHE = OUT_DIR / "batch2-cache"


# ------------------------------------------------------------ pure helpers
def posterior_p_positive(r, prior_sd: float = PRIOR_SD) -> dict:
    """Conjugate normal posterior P(edge>0), prior N(0, prior_sd^2),
    likelihood mean/SE from trades r."""
    r = np.asarray(r, float)
    n = len(r)
    if n == 0:
        return {"n": 0, "mean_r": None, "sd_r": None, "se_r": None,
                "post_mean_r": None, "post_sd_r": None, "p_positive": None}
    mean = float(r.mean())
    sd = float(r.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else float("inf")
    if se == 0 or not math.isfinite(se):
        post_mean, post_sd = 0.0, prior_sd
    else:
        pv, lv = prior_sd ** 2, se ** 2
        post_var = 1.0 / (1.0 / pv + 1.0 / lv)
        post_mean = post_var * (mean / lv)
        post_sd = math.sqrt(post_var)
    return {"n": int(n), "mean_r": mean, "sd_r": sd, "se_r": se,
            "post_mean_r": float(post_mean), "post_sd_r": float(post_sd),
            "p_positive": float(_NORM.cdf(post_mean / post_sd))}


def year_block_bootstrap(variant_trades, control_trades,
                         b: int = BOOT_B, seed: int = BOOT_SEED) -> dict:
    """Paired by calendar year: per-year total-R diff (variant -
    control) on path-0 trades; resample years with replacement."""
    def by_year(tr):
        if tr is None or len(tr) == 0:
            return {}
        yrs = pd.to_datetime(tr["decision_time"]).dt.year
        return tr.groupby(yrs)["r_multiple"].sum().to_dict()
    vy, cy = by_year(variant_trades), by_year(control_trades)
    years = sorted(set(vy) | set(cy))
    diffs = np.array([vy.get(y, 0.0) - cy.get(y, 0.0) for y in years])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(years), size=(b, len(years)))
    boot = diffs[idx].sum(axis=1)
    return {
        "years": [int(y) for y in years],
        "variant_total_r_by_year": {str(y): float(vy.get(y, 0.0))
                                    for y in years},
        "control_total_r_by_year": {str(y): float(cy.get(y, 0.0))
                                    for y in years},
        "diff_total_r_by_year": {str(y): float(d)
                                 for y, d in zip(years, diffs)},
        "observed_total_diff_r": float(diffs.sum()),
        "years_variant_ahead": int((diffs > 0).sum()),
        "n_year_blocks": len(years),
        "boot_b": b, "boot_seed": seed,
        "boot_share_gt0": float((boot > 0).mean()),
        "boot_ci95_total_diff_r": [float(np.percentile(boot, 2.5)),
                                   float(np.percentile(boot, 97.5))],
    }


def tilt_multiplier(pred: float, oof_pred) -> float:
    oof = np.asarray(oof_pred, float)
    oof = oof[~np.isnan(oof)]
    s = (float((oof < pred).sum()) + 0.5 * float((oof == pred).sum())) \
        / len(oof)
    return 0.75 + 0.5 * s


def config_hash(config: dict) -> str:
    canonical = json.dumps(config, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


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


def _timed_label_task(task):
    """Candidate trade at pullback-timed entry, aux frozen from T."""
    cand_pos, entry_t = task
    feats, bars, aux = G["feats"], G["dev_bars"], G["aux"]
    t = feats.index[cand_pos]
    entry_t = pd.Timestamp(entry_t)
    end = min(entry_t + pd.Timedelta(days=LABEL_HORIZON_DAYS),
              G["lockbox_start"])
    sl = bars[(bars.index >= entry_t) & (bars.index < end)]
    out = bt.candidate_trade(sl, entry_t, 1, G["cfg"],
                             sigma24_har=float(aux["sigma24_har"].loc[t]),
                             atr=float(aux["atr"].loc[t]))
    if out is None:
        return cand_pos, None
    return cand_pos, {"r": float(out["r_multiple"]),
                      "entry_price": float(out["entry_price"]),
                      "truncated": bool(out["exit_reason"] == "end")}


def _fit_task(task):
    pool_name, tr, te = task
    cand = G["pools"][pool_name]["cand"]
    X = G["pools"][pool_name]["X_base"]
    gate = meta.fit_gate_regression(X[tr], cand["r"].to_numpy(float)[tr],
                                    cand["time"].iloc[tr],
                                    cand["exit_time"].iloc[tr])
    pred = meta.predict_gate_regression(gate, X[te]) if len(te) \
        else np.array([])
    return {"score": pred, "oof": gate["oof_pred"],
            "oof_rank_ic": gate["oof_rank_ic"], "n_train": gate["n_train"]}


def _bt_task(task):
    """task: (decisions list[(time, side)], aux list[(time, sigma, atr)],
    allow_shorts). Returns trades df."""
    dec_rows, aux_rows, allow_shorts = task
    if not dec_rows:
        return pd.DataFrame(columns=["r_multiple", "side", "net_pnl",
                                     "decision_time"])
    dec = pd.DataFrame({"side": [s for _, s in dec_rows]},
                       index=pd.DatetimeIndex([t for t, _ in dec_rows]))
    aux_df = pd.DataFrame(
        {"sigma24_har": [a[1] for a in aux_rows],
         "atr": [a[2] for a in aux_rows]},
        index=pd.DatetimeIndex([a[0] for a in aux_rows]))
    cfg = replace(G["cfg"], allow_shorts=allow_shorts)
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

    # bull gate: 4800h SMA of hourly closes ending T-1h vs aux_close
    sma200d = warm_bars["close"].rolling(4800, min_periods=4800).mean()
    sma_at_dec = sma200d.reindex(feats.index - pd.Timedelta(hours=1))
    sma_at_dec.index = feats.index
    bull = (feats["aux_close"] > sma_at_dec).fillna(False).to_numpy(bool)
    bull_frac = float(bull.mean())
    bull_episodes = int((bull & ~np.concatenate([[False], bull[:-1]])).sum())
    print(f"bull gate ON {bull_frac:.3f} of decision rows, "
          f"{bull_episodes} episodes", flush=True)

    base_X = feats[list(FEATURES_CORE) + list(FEATURES_GATED)].to_numpy(float)
    base_X = np.column_stack(
        [base_X, np.isnan(feats["dvol_z"].to_numpy(float)).astype(float)])

    pool_defs = {"base": rule.RuleParams(),
                 "loose": replace(rule.RuleParams(), er72_min=0.24)}
    pools = {}
    for name, params in pool_defs.items():
        signals = rule.trend_signals(feats, params)
        cand_pos = np.where(signals["side"].to_numpy() != 0)[0]
        pools[name] = {"params": params, "signals": signals,
                       "cand_pos": cand_pos}
    assert int((pools["base"]["signals"]["side"] == 1).sum()) == 460
    assert int((pools["base"]["signals"]["side"] == -1).sum()) == 298
    G.update(feats=feats, dev_bars=dev_bars, aux=aux, cfg=cfg,
             lockbox_start=lockbox_start, pools=pools)

    pool = mp.get_context("fork").Pool(4)
    label_tasks = [(name, int(p)) for name in pool_defs
                   for p in pools[name]["cand_pos"]]
    CACHE.mkdir(parents=True, exist_ok=True)
    _lc = CACHE / "labels.pkl"
    if _lc.exists():
        label_out = pickle.loads(_lc.read_bytes()); _ts("labels from cache")
    else:
        label_out = {(nm, p): lab for nm, p, lab in
                     pool.map(_label_task, label_tasks)}
        _lc.write_bytes(pickle.dumps(label_out))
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
              f"{int((cand['side']==-1).sum())}S)", flush=True)
    pool.close(); pool.join()
    pool = mp.get_context("fork").Pool(4)  # refork with cand/X in G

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

    # regression fits on loose pool (trials 38/39 share fits)
    CACHE.mkdir(parents=True, exist_ok=True)
    _fc = CACHE / "fits_loose.pkl"
    if _fc.exists():
        fits_loose = pickle.loads(_fc.read_bytes()); _ts("fits from cache")
    else:
        _ts("fitting regression meta, loose pool, 66 splits...")
        fits_loose = pool.map(_fit_task,
                              [("loose", tr, te) for tr, te in split_tts["loose"]])
        _fc.write_bytes(pickle.dumps(fits_loose))
    ic_loose = [f["oof_rank_ic"] for f in fits_loose]
    print(f"loose oof rank IC median {np.median(ic_loose):.4f}", flush=True)

    def decisions_for(pool_name, cand_idx, timing=False, bull_gate=False):
        """(dec_rows, aux_rows, kept_cand_idx) long-only."""
        cand = pools[pool_name]["cand"]
        dec_rows, aux_rows, kept = [], [], []
        seen = set()
        for ci in cand_idx:
            if int(cand["side"].iloc[ci]) < 0:
                continue
            pos = int(cand["pos"].iloc[ci])
            if bull_gate and not bull[pos]:
                continue
            t = feats.index[pos]
            entry_t = t
            if timing:
                entry_t = pullback_entry_time(
                    t, 1, float(feats["aux_close"].loc[t]),
                    float(feats["aux_r_frac"].loc[t]), dev_bars["close"])
                if entry_t is None or entry_t >= lockbox_start:
                    continue
            if entry_t in seen:
                continue
            seen.add(entry_t)
            dec_rows.append((entry_t, 1))
            aux_rows.append((entry_t, float(aux["sigma24_har"].loc[t]),
                             float(aux["atr"].loc[t])))
            kept.append(int(ci))
        return dec_rows, aux_rows, kept

    def evaluate(pool_name, selector, cache_key=None):
        """selector(split_i, test_cand_idx) -> (cand_idx, timing,
        bull_gate, tilt_map or None). Returns metrics + path0 trades."""
        bt_tasks, tilt_maps = [], []
        for si, (tr, te) in enumerate(split_tts[pool_name]):
            cand_idx, timing, bull_gate, tilt_map = selector(si, te)
            dec_rows, aux_rows, kept = decisions_for(
                pool_name, cand_idx, timing=timing, bull_gate=bull_gate)
            bt_tasks.append((dec_rows, aux_rows, False))
            tilt_maps.append(tilt_map)
        _cf = CACHE / f"split_trades_{cache_key}.pkl" if cache_key else None
        if _cf is not None and _cf.exists():
            split_trades = pickle.loads(_cf.read_bytes())
            _ts(f"split trades {cache_key} from cache")
        else:
            split_trades = pool.map(_bt_task, bt_tasks)
            if _cf is not None:
                _cf.write_bytes(pickle.dumps(split_trades))
        cand = pools[pool_name]["cand"]
        for si, trades in enumerate(split_trades):
            if tilt_maps[si] and len(trades):
                m = trades["decision_time"].map(tilt_maps[si])
                assert m.notna().all(), "tilt map missing a trade"
                trades = trades.copy()
                trades["r_multiple"] = trades["r_multiple"] * m.to_numpy()
                trades["net_pnl"] = trades["net_pnl"] * m.to_numpy()
                trades["tilt_m"] = m.to_numpy()
                split_trades[si] = trades
        pooled = pool_paths([[split_trades[i] for i in p]
                             for p in paths_idx])
        frames = [split_trades[i] for i in path0_ids
                  if len(split_trades[i])]
        path0 = pd.concat(frames) if frames else pd.DataFrame(
            columns=["r_multiple", "side", "net_pnl", "decision_time"])
        return pooled, path0, split_trades

    def trial_metrics(pooled, path0):
        s0 = summarize_trades(path0)
        r = path0["r_multiple"].to_numpy(float) if len(path0) else np.array([])
        from2021 = path0[pd.to_datetime(path0["decision_time"])
                         >= "2021-01-01"] if len(path0) else path0
        s21 = summarize_trades(from2021)
        r_sorted = np.sort(r)[::-1]
        ex_top = r_sorted[1:] if len(r_sorted) > 1 else np.array([])
        ex_top3 = r_sorted[3:] if len(r_sorted) > 3 else np.array([])
        return {
            "cpcv_median_expectancy_r": pooled["median_expectancy_r"],
            "cpcv_mean_expectancy_r": float(np.mean(
                [e for e in pooled["path_expectancy_r"] if e is not None])),
            "cpcv_paths_positive": pooled["paths_positive"],
            "cpcv_path_expectancy_r": pooled["path_expectancy_r"],
            "cpcv_path_n_trades": pooled["path_n_trades"],
            "cpcv_path_total_r": pooled["path_total_r"],
            "path0_n_trades": s0["n_trades"],
            "path0_total_r": s0["total_r"],
            "path0_expectancy_r": s0["expectancy_r"],
            "path0_win_rate": s0["win_rate"],
            "turnover_per_month": s0["n_trades"] / dev_months,
            "max_trade_r": float(r.max()) if len(r) else None,
            "max_trade_share_of_total_r": (
                float(r.max() / s0["total_r"])
                if len(r) and s0["total_r"] > 0 else None),
            "ex_top_trade_expectancy_r": (
                float(ex_top.mean()) if len(ex_top) else None),
            "ex_top_trade_total_r": float(ex_top.sum()) if len(ex_top) else None,
            "ex_top3_expectancy_r": (
                float(ex_top3.mean()) if len(ex_top3) else None),
            "from2021_n": s21["n_trades"],
            "from2021_total_r": s21["total_r"],
            "from2021_expectancy_r": s21["expectancy_r"],
            "posterior_full": posterior_p_positive(r),
            "posterior_2021plus": posterior_p_positive(
                from2021["r_multiple"].to_numpy(float)
                if len(from2021) else np.array([])),
        }

    trials: dict[int, dict] = {}
    path0_by_trial: dict[int, pd.DataFrame] = {}

    def run_trial(tid, key, desc, pool_name, selector, config_extra):
        pooled, path0, _ = evaluate(pool_name, selector, cache_key=key)
        m = trial_metrics(pooled, path0)
        config = {"batch": "batch2-longs", "pool": pool_name,
                  "rule": asdict(pools[pool_name]["params"]),
                  "fee": cfg.fee, "longonly": True,
                  "dev": [str(feats.index.min()), str(feats.index.max())],
                  "lockbox_start": str(lockbox_start),
                  "sub_runs": 66, "purge": 20, "embargo": 28,
                  **config_extra}
        trials[tid] = {"trial_id_assigned": tid, "key": key,
                       "description": desc, "config": config,
                       "metrics": m}
        path0_by_trial[tid] = path0
        print(f"trial {tid} {key}: median={m['cpcv_median_expectancy_r']:.4f} "
              f"path0 n={m['path0_n_trades']} totR={m['path0_total_r']:.2f} "
              f"exp={m['path0_expectancy_r']:.4f} "
              f"2021+ n={m['from2021_n']} exp={m['from2021_expectancy_r']} "
              f"P21={m['posterior_2021plus']['p_positive']:.3f} "
              f"Pfull={m['posterior_full']['p_positive']:.3f}", flush=True)
        return m

    # 36 / 37 ungated
    run_trial(36, "ungated_base",
              "batch2-longs ungated long pool er72>=0.30 CPCV", "base",
              lambda si, te: (te, False, False, None),
              {"meta_kind": "none", "execution": "ungated"})
    run_trial(37, "ungated_loose",
              "batch2-longs ungated long pool er72>=0.24 CPCV", "loose",
              lambda si, te: (te, False, False, None),
              {"meta_kind": "none", "execution": "ungated"})

    # 38 sizing tilt (all loose longs, m by pred rank vs inner OOF)
    def sel_tilt(si, te):
        cand = pools["loose"]["cand"]
        fit = fits_loose[si]
        tilt_map = {}
        for ci, pred in zip(te, fit["score"]):
            if int(cand["side"].iloc[ci]) == 1:
                tilt_map[cand["time"].iloc[ci]] = tilt_multiplier(
                    float(pred), fit["oof"])
        return te, False, False, tilt_map
    m38 = run_trial(38, "regression_tilt_loose",
                    "batch2-longs regression meta loose pool sizing tilt "
                    "0.75-1.25x by predicted-R rank CPCV", "loose",
                    sel_tilt,
                    {"meta_kind": "regression", "features": "X_base",
                     "execution": "sizing_tilt",
                     "tilt": "m=0.75+0.5*rank(pred vs split inner-OOF pred)",
                     "clip_r": list(meta.REG_CLIP)})
    # exposure-cap potential-binding count on path0 tilt trades
    p38 = path0_by_trial[38]
    if "tilt_m" in p38.columns:
        pot = int(((p38["tranches"] == 3)
                   & (p38["r_frac"] < 0.02 * p38["tilt_m"])).sum())
        m38["tilt_exposure_cap_potential_binding_path0_trades"] = pot
        m38["tilt_m_mean_path0_trades"] = float(p38["tilt_m"].mean())

    # 39 skip bottom 30%
    def sel_skip30(si, te):
        fit = fits_loose[si]
        oof = fit["oof"][~np.isnan(fit["oof"])]
        thr = float(np.quantile(oof, 0.30))
        return te[fit["score"] > thr], False, False, None
    run_trial(39, "regression_skip30_loose",
              "batch2-longs regression meta loose pool skip bottom 30% CPCV",
              "loose", sel_skip30,
              {"meta_kind": "regression", "features": "X_base",
               "execution": "skip_bottom_30pct",
               "threshold": "pred > q30(split inner-OOF pred)",
               "clip_r": list(meta.REG_CLIP)})

    # 40 pullback timing, ungated loose
    run_trial(40, "pullback_loose",
              "batch2-longs pullback timing loose pool ungated CPCV",
              "loose", lambda si, te: (te, True, False, None),
              {"meta_kind": "none", "execution": "timing",
               "pullback_r": 0.25, "pullback_bars": 6})

    # 41 bull-gated base longs
    run_trial(41, "bull_gated_base",
              "batch2-longs bull-gated longs close>200dSMA ungated base CPCV",
              "base", lambda si, te: (te, False, True, None),
              {"meta_kind": "none", "execution": "bull_gate",
               "bull_gate": "aux_close > mean(4800 hourly closes ending T-1h)"})

    # paired year-block bootstrap vs own ungated pool
    for tid, ctrl in ((37, 36), (38, 37), (39, 37), (40, 37), (41, 36)):
        boot = year_block_bootstrap(path0_by_trial[tid],
                                    path0_by_trial[ctrl])
        boot["control_trial_assigned"] = ctrl
        trials[tid]["metrics"]["bootstrap_vs_ungated"] = boot
        print(f"bootstrap {tid} vs {ctrl}: diff="
              f"{boot['observed_total_diff_r']:.2f}R share>0="
              f"{boot['boot_share_gt0']:.3f} CI95="
              f"{boot['boot_ci95_total_diff_r']}", flush=True)
    trials[36]["metrics"]["bootstrap_vs_ungated"] = None

    for tid in trials:
        m = trials[tid]["metrics"]
        m["gate_p2021_ge_0.60"] = bool(
            m["posterior_2021plus"]["p_positive"] is not None
            and m["posterior_2021plus"]["p_positive"] >= 0.60)
        m["gate_pfull_ge_0.90"] = bool(
            m["posterior_full"]["p_positive"] is not None
            and m["posterior_full"]["p_positive"] >= 0.90)

    # ---------------- pullback decomposition (trial 40)
    _ts("pullback decomposition...")
    cand_loose = pools["loose"]["cand"]
    long_idx = np.where(cand_loose["side"].to_numpy() == 1)[0]
    taken, skipped = [], []
    for ci in long_idx:
        pos = int(cand_loose["pos"].iloc[ci])
        t = feats.index[pos]
        entry_t = pullback_entry_time(
            t, 1, float(feats["aux_close"].loc[t]),
            float(feats["aux_r_frac"].loc[t]), dev_bars["close"])
        if entry_t is None or entry_t >= lockbox_start:
            skipped.append(int(ci))
        else:
            taken.append((int(ci), pos, t, entry_t))
    _tc = CACHE / "timed_labels.pkl"
    if _tc.exists():
        timed_out = pickle.loads(_tc.read_bytes())
    else:
        timed_out = dict(pool.map(
            _timed_label_task, [(pos, str(entry_t))
                                for _, pos, _, entry_t in taken]))
        _tc.write_bytes(pickle.dumps(timed_out))

    def label_stats(idxs):
        sub = cand_loose.iloc[idxs]
        ok = sub[~sub["truncated"]]
        ok21 = ok[ok["time"] >= "2021-01-01"]
        return {"n_candidates": int(len(sub)),
                "n_labeled_nontruncated": int(len(ok)),
                "label_mean_r": float(ok["r"].mean()) if len(ok) else None,
                "label_total_r": float(ok["r"].sum()) if len(ok) else None,
                "label_mean_r_2021plus": (
                    float(ok21["r"].mean()) if len(ok21) else None),
                "n_2021plus": int(len(ok21))}

    paired_rows = []
    for ci, pos, t, entry_t in taken:
        lab = cand_loose.iloc[ci]
        timed = timed_out.get(pos)
        if timed is None or lab["truncated"] or timed["truncated"]:
            continue
        r_frac = float(feats["aux_r_frac"].loc[t])
        open_t = float(dev_bars["open"].loc[t]) if t in dev_bars.index \
            else np.nan
        paired_rows.append({
            "time": t, "entry_t": entry_t,
            "immediate_r": float(lab["r"]), "timed_r": timed["r"],
            "fill_improvement_r": (open_t - timed["entry_price"])
            / open_t / r_frac,
            "fill_vs_ref_r": (float(feats["aux_close"].loc[t])
                              - timed["entry_price"])
            / float(feats["aux_close"].loc[t]) / r_frac,
            "r_frac": r_frac,
            "stop_dist_price_immediate": open_t * r_frac,
            "stop_dist_price_timed": timed["entry_price"] * r_frac,
            "delay_h": (entry_t - t).total_seconds() / 3600})
    pr = pd.DataFrame(paired_rows)
    ungated40 = path0_by_trial[37]
    skipped_times = set(cand_loose["time"].iloc[skipped])
    exec_skipped = ungated40[pd.to_datetime(ungated40["decision_time"])
                             .isin(skipped_times)] \
        if len(ungated40) else ungated40
    decomp = {
        "loose_long_candidates": int(len(long_idx)),
        "taken": int(len(taken)), "skipped": int(len(skipped)),
        "taken_share": len(taken) / len(long_idx),
        "skipped_candidate_label": label_stats(skipped),
        "taken_candidate_label_immediate": label_stats(
            [ci for ci, _, _, _ in taken]),
        "paired_n": int(len(pr)),
        "paired_immediate_mean_r": float(pr["immediate_r"].mean()),
        "paired_timed_mean_r": float(pr["timed_r"].mean()),
        "paired_diff_mean_r": float((pr["timed_r"]
                                     - pr["immediate_r"]).mean()),
        "paired_diff_total_r": float((pr["timed_r"]
                                      - pr["immediate_r"]).sum()),
        "fill_improvement_r_mean": float(pr["fill_improvement_r"].mean()),
        "fill_improvement_r_median": float(pr["fill_improvement_r"].median()),
        "fill_vs_ref_close_r_mean": float(pr["fill_vs_ref_r"].mean()),
        "delay_h_mean": float(pr["delay_h"].mean()),
        "delay_h_median": float(pr["delay_h"].median()),
        "r_frac_mean_taken": float(pr["r_frac"].mean()),
        "r_frac_mean_skipped": float(feats["aux_r_frac"].loc[
            cand_loose["time"].iloc[skipped]].mean()) if skipped else None,
        "stop_distance_pct_change": 0.0,
        "stop_distance_note": "r_frac frozen from decision T in both "
                              "entries, so % stop distance identical by "
                              "construction; price distance scales with "
                              "entry price",
        "stop_dist_price_mean_immediate": float(
            pr["stop_dist_price_immediate"].mean()),
        "stop_dist_price_mean_timed": float(
            pr["stop_dist_price_timed"].mean()),
        "executed_ungated_path0_trades_on_skipped_decisions": {
            "n": int(len(exec_skipped)),
            "total_r": float(exec_skipped["r_multiple"].sum())
            if len(exec_skipped) else 0.0,
            "mean_r": float(exec_skipped["r_multiple"].mean())
            if len(exec_skipped) else None},
    }
    trials[40]["metrics"]["pullback_decomposition"] = decomp
    print(json.dumps(decomp, indent=1, default=str), flush=True)

    # ---------------- week-1 measurement (0 trials)
    _ts("week1 measurement...")

    def full_dev(pool_name, longonly):
        cand = pools[pool_name]["cand"]
        dec_rows, aux_rows = [], []
        for ci in range(len(cand)):
            s = int(cand["side"].iloc[ci])
            if longonly and s < 0:
                continue
            t = cand["time"].iloc[ci]
            dec_rows.append((t, s))
            aux_rows.append((t, float(aux["sigma24_har"].loc[t]),
                             float(aux["atr"].loc[t])))
        trades = _bt_task((dec_rows, aux_rows, not longonly))
        s = summarize_trades(trades)
        out = {"n_trades": s["n_trades"], "total_r": s["total_r"],
               "expectancy_r": s["expectancy_r"],
               "long_n": s["long_n"], "long_total_r": s.get("long_total_r"),
               "long_expectancy_r": s["long_expectancy_r"],
               "short_n": s["short_n"],
               "short_total_r": s.get("short_total_r"),
               "short_expectancy_r": s["short_expectancy_r"]}
        if len(trades):
            t21 = trades[pd.to_datetime(trades["decision_time"])
                         >= "2021-01-01"]
            s21 = summarize_trades(t21)
            out.update({"from2021_n": s21["n_trades"],
                        "from2021_total_r": s21["total_r"],
                        "from2021_expectancy_r": s21["expectancy_r"]})
        return out

    fd = {f"{p}_{'longonly' if lo else 'both'}": full_dev(p, lo)
          for p in ("base", "loose") for lo in (True, False)}
    sanity = {
        "trial8_er24_both_total_r_40.91138778272668": fd["loose_both"],
        "trial16_base_longonly_total_r_46.8101018373209": fd["base_longonly"],
        "trial1_base_both_total_r_29.864404903229406": fd["base_both"],
    }

    def pool_label_stats(pool_name):
        cand = pools[pool_name]["cand"]
        out = {}
        for s, nm in ((1, "long"), (-1, "short")):
            sub = cand[(cand["side"] == s) & ~cand["truncated"]]
            sub21 = sub[sub["time"] >= "2021-01-01"]
            out[nm] = {"n_candidates": int((cand["side"] == s).sum()),
                       "n_labeled": int(len(sub)),
                       "label_mean_r": float(sub["r"].mean()),
                       "label_total_r": float(sub["r"].sum()),
                       "label_mean_r_2021plus": float(sub21["r"].mean())
                       if len(sub21) else None,
                       "n_2021plus": int(len(sub21))}
        return out

    def train_n_ess(pool_name):
        cand = pools[pool_name]["cand"]
        ns, ess = [], []
        for tr, te in split_tts[pool_name]:
            ns.append(len(tr))
            w = meta.uniqueness_weights(cand["time"].iloc[tr],
                                        cand["exit_time"].iloc[tr])
            ess.append(float(w.sum() ** 2 / (w ** 2).sum()))
        return {"train_n_median": float(np.median(ns)),
                "train_n_min": int(np.min(ns)), "train_n_max": int(np.max(ns)),
                "uniqueness_ess_median": float(np.median(ess)),
                "uniqueness_ess_min": float(np.min(ess)),
                "uniqueness_ess_max": float(np.max(ess))}

    # early/late descriptive
    donch = feats["donchian72_pos"].to_numpy(float)
    age = np.zeros(n, int)
    for i in range(1, n):
        age[i] = age[i - 1] + 1 if donch[i] >= 0.80 and donch[i - 1] >= 0.80 \
            else 0
    er = feats["er72"].to_numpy(float)
    er_slope4 = er - np.concatenate([np.full(4, np.nan), er[:-4]])
    ext = feats["ema72_dist_atr"].to_numpy(float)

    def early_late(pool_name):
        cand = pools[pool_name]["cand"]
        rows = []
        for ci in range(len(cand)):
            if int(cand["side"].iloc[ci]) != 1:
                continue
            pos = int(cand["pos"].iloc[ci])
            if ext[pos] >= 4 or (not np.isnan(er_slope4[pos])
                                 and er_slope4[pos] < -0.10):
                bucket = "LATE"
            elif age[pos] <= 4 and ext[pos] <= 2:
                bucket = "EARLY"
            else:
                bucket = "MID"
            rows.append({"bucket": bucket, "r": cand["r"].iloc[ci],
                         "truncated": bool(cand["truncated"].iloc[ci]),
                         "time": cand["time"].iloc[ci]})
        df = pd.DataFrame(rows)
        out = {}
        for b in ("EARLY", "MID", "LATE"):
            sub = df[df["bucket"] == b]
            ok = sub[~sub["truncated"]]
            ok21 = ok[ok["time"] >= "2021-01-01"]
            out[b] = {"n_candidates": int(len(sub)),
                      "share": float(len(sub) / len(df)) if len(df) else None,
                      "label_mean_r": float(ok["r"].mean())
                      if len(ok) else None,
                      "n_2021plus": int(len(ok21)),
                      "label_mean_r_2021plus": float(ok21["r"].mean())
                      if len(ok21) else None}
        return out

    week1 = {
        "plus40.91R_answer": "NO — trial 8 +40.911R / 456 trades is the "
                             "BOTH-SIDE full-dev single backtest at "
                             "er72>=0.24; long-only loose is in "
                             "full_dev_single_backtest.loose_longonly",
        "full_dev_single_backtest": fd,
        "sanity_vs_recorded_trials": sanity,
        "candidate_label_stats": {p: pool_label_stats(p)
                                  for p in ("base", "loose")},
        "ic_pool_n": {
            "base_batch1_regression": {
                **train_n_ess("base"),
                "n_candidates_total": int(len(pools["base"]["cand"])),
                "oof_rank_ic_median_recorded_batch1": 0.07966943620443342,
                "note": "IC = median over 66 splits of inner-OOF Spearman "
                        "on train candidates (long+short); n per split = "
                        "train_n, effective n = uniqueness ESS"},
            "loose_batch2_regression": {
                **train_n_ess("loose"),
                "n_candidates_total": int(len(pools["loose"]["cand"])),
                "oof_rank_ic_median": float(np.median(ic_loose)),
                "oof_rank_ic_min": float(np.min(ic_loose)),
                "oof_rank_ic_max": float(np.max(ic_loose))}},
        "early_late_long_candidates": {p: early_late(p)
                                       for p in ("base", "loose")},
        "bull_gate": {"on_fraction_decision_rows": bull_frac,
                      "episodes": bull_episodes,
                      "base_long_candidates_passing": int(sum(
                          1 for ci in range(len(pools["base"]["cand"]))
                          if int(pools["base"]["cand"]["side"].iloc[ci]) == 1
                          and bull[int(pools["base"]["cand"]["pos"]
                                       .iloc[ci])])),
                      "base_long_candidates": int(
                          (pools["base"]["cand"]["side"] == 1).sum())},
    }

    # ledger entries (returned, NOT appended)
    ledger_entries = []
    for tid in sorted(trials):
        tr = trials[tid]
        m = tr["metrics"]
        boot = m.get("bootstrap_vs_ungated")
        metrics = {k: m[k] for k in (
            "cpcv_median_expectancy_r", "cpcv_mean_expectancy_r",
            "cpcv_paths_positive", "cpcv_path_expectancy_r",
            "path0_n_trades", "path0_total_r", "path0_expectancy_r",
            "from2021_n", "from2021_total_r", "from2021_expectancy_r",
            "turnover_per_month", "max_trade_share_of_total_r",
            "ex_top_trade_expectancy_r")}
        metrics["posterior_p2021plus"] = m["posterior_2021plus"]["p_positive"]
        metrics["posterior_pfull"] = m["posterior_full"]["p_positive"]
        metrics["bootstrap_vs_ungated_share_gt0"] = \
            boot["boot_share_gt0"] if boot else None
        metrics["bootstrap_vs_ungated_total_diff_r"] = \
            boot["observed_total_diff_r"] if boot else None
        ledger_entries.append({
            "trial_id": tid,
            "ts_utc": datetime.now(timezone.utc).isoformat(),
            "description": tr["description"],
            "config": tr["config"],
            "config_hash": config_hash(tr["config"]),
            "metrics": metrics,
            "note": "assigned id; on-disk ledger already has batch-1 "
                    "36-39 — coordinator to renumber on append"})

    results = {
        "batch": "batch2-longs", "date": "2026-12-19",
        "dev": [str(feats.index.min()), str(feats.index.max())],
        "lockbox_start": str(lockbox_start), "lockbox_read": False,
        "production_or_seated_changes": "none",
        "ledger_appended": False,
        "ledger_collision_note": "on-disk trial_ledger.json max id is 39 "
                                 "(batch-1 orth/loose = 36-39); entries "
                                 "returned under assigned 36-41 for "
                                 "coordinator renumbering",
        "trials": {str(k): v for k, v in trials.items()},
        "week1_measurement_0_trials": week1,
        "ledger_entries": ledger_entries,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "batch2-longs.json").write_text(
        json.dumps(results, indent=1, default=str))
    (OUT_DIR / "batch2-longs.md").write_text(render_md(results))
    pool.close(); pool.join()
    print("wrote", OUT_DIR / "batch2-longs.json", "and .md", flush=True)
    return results


def _fmt(x, nd=3):
    return "—" if x is None else f"{x:+.{nd}f}"


def render_md(results: dict) -> str:
    trials = results["trials"]
    lines = [
        "# Book #6 batch 2 — longs (trials 36–41 assigned) + week-1 "
        "measurement",
        "",
        "2026-12-19. Kass approved; Claude round 4 converged specs. "
        "Dev 2018-01-01 → 2026-06-18 18:00, lockbox unread, no "
        "production/seated changes. CPCV same as batch 1 (66 splits, "
        "11 paths, path 0 diagnostics). Posterior prior SD 0.15R; "
        "gates P(2021+)>0 ≥0.60 and P(full)>0 ≥0.90. Paired "
        "year-block bootstrap (9 blocks, B=20000) vs own ungated pool "
        "on path-0 total R.",
        "",
        "**Ledger collision:** on-disk ledger already holds batch-1 "
        "trials 36–39; entries below carry assigned ids 36–41 and were "
        "NOT appended — coordinator to renumber.",
        "",
        "| trial | variant | CPCV median | paths+ | path0 n | path0 "
        "total R | path0 exp | 2021+ n | 2021+ exp | P2021 | Pfull | "
        "max share | ex-top exp | boot vs ungated ΔR (share>0) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for tid in sorted(trials, key=int):
        tr = trials[tid]
        m = tr["metrics"]
        boot = m.get("bootstrap_vs_ungated")
        boot_s = ("control" if boot is None else
                  f"{boot['observed_total_diff_r']:+.2f}R vs "
                  f"{boot['control_trial_assigned']} "
                  f"({boot['boot_share_gt0']:.2f})")
        lines.append(
            f"| {tid} | {tr['key']} | "
            f"{_fmt(m['cpcv_median_expectancy_r'])}R | "
            f"{m['cpcv_paths_positive']}/11 | {m['path0_n_trades']} | "
            f"{m['path0_total_r']:+.2f} | {_fmt(m['path0_expectancy_r'])}R | "
            f"{m['from2021_n']} | {_fmt(m['from2021_expectancy_r'])}R | "
            f"{m['posterior_2021plus']['p_positive']:.3f} | "
            f"{m['posterior_full']['p_positive']:.3f} | "
            f"{'—' if m['max_trade_share_of_total_r'] is None else format(m['max_trade_share_of_total_r'], '.1%')} | "
            f"{_fmt(m['ex_top_trade_expectancy_r'])}R | {boot_s} |")
    w = results["week1_measurement_0_trials"]
    fd = w["full_dev_single_backtest"]
    d = trials["40"]["metrics"]["pullback_decomposition"]
    lines += [
        "",
        "## Week-1 measurement (0 trials)",
        "",
        f"- **+40.91R long-only? No.** Trial 8 (+40.911R, 456 trades) "
        f"is both-side er72≥0.24 full-dev. Long-only loose full-dev: "
        f"n={fd['loose_longonly']['n_trades']}, "
        f"total {fd['loose_longonly']['total_r']:+.2f}R, "
        f"exp {_fmt(fd['loose_longonly']['expectancy_r'])}R. "
        f"Long-only base: n={fd['base_longonly']['n_trades']}, "
        f"total {fd['base_longonly']['total_r']:+.2f}R "
        f"(trial 16 recorded +46.81R). Both-side base: "
        f"{fd['base_both']['total_r']:+.2f}R / "
        f"{fd['base_both']['n_trades']} (trial 1 +29.86R).",
        f"- Candidate pools: base "
        f"{w['candidate_label_stats']['base']['long']['n_candidates']}L/"
        f"{w['candidate_label_stats']['base']['short']['n_candidates']}S, "
        f"loose {w['candidate_label_stats']['loose']['long']['n_candidates']}L/"
        f"{w['candidate_label_stats']['loose']['short']['n_candidates']}S. "
        f"Candidate-label mean R base long "
        f"{_fmt(w['candidate_label_stats']['base']['long']['label_mean_r'])}R, "
        f"base short "
        f"{_fmt(w['candidate_label_stats']['base']['short']['label_mean_r'])}R, "
        f"loose long "
        f"{_fmt(w['candidate_label_stats']['loose']['long']['label_mean_r'])}R, "
        f"loose short "
        f"{_fmt(w['candidate_label_stats']['loose']['short']['label_mean_r'])}R.",
        f"- Pool n behind IC≈0.08: base regression inner-OOF per split "
        f"train n median "
        f"{w['ic_pool_n']['base_batch1_regression']['train_n_median']:.0f} "
        f"(range {w['ic_pool_n']['base_batch1_regression']['train_n_min']}–"
        f"{w['ic_pool_n']['base_batch1_regression']['train_n_max']}), "
        f"uniqueness ESS median "
        f"{w['ic_pool_n']['base_batch1_regression']['uniqueness_ess_median']:.0f}; "
        f"loose pool train n median "
        f"{w['ic_pool_n']['loose_batch2_regression']['train_n_median']:.0f}, "
        f"ESS {w['ic_pool_n']['loose_batch2_regression']['uniqueness_ess_median']:.0f}, "
        f"loose inner-OOF rank IC median "
        f"{w['ic_pool_n']['loose_batch2_regression']['oof_rank_ic_median']:+.3f}.",
        f"- Bull gate ON {w['bull_gate']['on_fraction_decision_rows']:.1%} "
        f"of decision rows, {w['bull_gate']['episodes']} episodes; "
        f"{w['bull_gate']['base_long_candidates_passing']}/"
        f"{w['bull_gate']['base_long_candidates']} base long candidates pass.",
        "",
        "Early/late long candidates (descriptive; LATE ext≥4 ATR or "
        "ER slope4<−0.10; EARLY donch-age≤4 & ext≤2 ATR; label mean R):",
        "",
        "| pool | EARLY n (mean R) | MID n (mean R) | LATE n (mean R) |",
        "|---|---|---|---|",
    ]
    for p in ("base", "loose"):
        e = w["early_late_long_candidates"][p]
        lines.append(
            f"| {p} | {e['EARLY']['n_candidates']} "
            f"({_fmt(e['EARLY']['label_mean_r'])}R) | "
            f"{e['MID']['n_candidates']} ({_fmt(e['MID']['label_mean_r'])}R) | "
            f"{e['LATE']['n_candidates']} ({_fmt(e['LATE']['label_mean_r'])}R) |")
    lines += [
        "",
        "## Pullback decomposition (trial 40, candidate level)",
        "",
        f"- Loose long candidates {d['loose_long_candidates']}: taken "
        f"{d['taken']} ({d['taken_share']:.1%}), skipped {d['skipped']}.",
        f"- Skipped immediate-entry label expectancy "
        f"{_fmt(d['skipped_candidate_label']['label_mean_r'])}R "
        f"(n={d['skipped_candidate_label']['n_labeled_nontruncated']}, "
        f"2021+ {_fmt(d['skipped_candidate_label']['label_mean_r_2021plus'])}R "
        f"n={d['skipped_candidate_label']['n_2021plus']}); taken immediate "
        f"{_fmt(d['taken_candidate_label_immediate']['label_mean_r'])}R.",
        f"- Paired taken (n={d['paired_n']}): immediate "
        f"{_fmt(d['paired_immediate_mean_r'])}R → timed "
        f"{_fmt(d['paired_timed_mean_r'])}R "
        f"(Δ {_fmt(d['paired_diff_mean_r'])}R/trade, "
        f"{d['paired_diff_total_r']:+.2f}R total).",
        f"- Fill improvement mean {_fmt(d['fill_improvement_r_mean'])}R "
        f"(median {_fmt(d['fill_improvement_r_median'])}R) vs immediate "
        f"open; delay mean {d['delay_h_mean']:.1f}h.",
        f"- Stop distance: % unchanged by construction (r_frac frozen "
        f"from T); mean r_frac taken {d['r_frac_mean_taken']:.4f} vs "
        f"skipped {d['r_frac_mean_skipped']:.4f}.",
        f"- Executed ungated-loose path-0 trades on skipped decisions: "
        f"n={d['executed_ungated_path0_trades_on_skipped_decisions']['n']}, "
        f"total {d['executed_ungated_path0_trades_on_skipped_decisions']['total_r']:+.2f}R.",
        "",
        "Full per-year bootstrap tables, path arrays, and ledger "
        "entries: batch2-longs.json. Code: "
        "src/book6/challenger2_longs.py (spec frozen in docstring "
        "before running).",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()

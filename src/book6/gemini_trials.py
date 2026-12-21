"""Gemini trials — PRE-REGISTERED 2026-12-20 before any evaluation.

Kass approved 2026-12-19: DI veto + temporal sample weighting as
counted challenger trials, crown rule applies, no seat change unless
crown-eligible. Specs recalibrated with Claude (chat 056b3faf, round
8 converged 2026-12-20) BEFORE running; two factual corrections to
that reply are folded in and stated: FEATURES_CORE has TWO calendar
features (cal_sin/cal_cos), so core-minus-calendar = 23 features,
not 21; X_base28's extra three are dvol_z, dvol_chg_24h and the
DVOL-missing flag, all excluded here.

TRIAL A — DI veto on Book #6 base long candidates (Book #6 ledger
60 -> 61, one trial; placebo mandatory, 0 extra trials):
- DI (FreqAI/CAST form): DI_k = d_k / dbar, d_k = min Euclidean
  distance to the reference set in normalized feature space,
  dbar = mean over reference points of their mean distance to the
  OTHER reference points (self excluded).
- Reference: causal expanding — base LONG candidates strictly
  before the candidate (vetoed candidates still enter the reference;
  the setup was seen), features only. No CPCV (CPCV references
  would include the future; not deployable). Minimum 30 reference
  candidates before any veto; earlier candidates execute.
- Features: core23 = FEATURES_CORE minus cal_sin/cal_cos.
  Median-impute + MinMax(-1,1) fit on the reference only, no
  clipping (out-of-range is the outlier signal).
- Threshold: veto iff DI > 90th percentile of the reference's own
  leave-one-out DI (numpy linear quantile). Fixed 1.0 rejected in
  recalibration: veto rate depends on reference size.
- Count-only sanity first (0 trials): overall eligible veto rate
  expected ~8-15%; outside that = bug hunt, never re-specify.
- Evaluation: full-dev sequential single timeline (dev
  2018-01-01..2026-06-18 18:00 decision rows, lockbox from
  2026-06-19 sliced off before computation, never read), long-only,
  fees 0.15%/side, seated exit stack, risk 0.5%/R. Fast Sim
  (challenger3, exact replica) validated against run_backtest on
  the base signals in-run; base must reproduce n=154, total
  +46.81R (batch-2/3 full-dev headline) or the run stops.
- Placebo: 1000 draws, same veto count stratified by calendar
  year among eligible (>=30 reference) candidates, sequential Sim
  rerun each draw, p = (1 + #{placebo total R >= DI total R})/1001,
  seed 20261220.
- Bar (all legs; recorder leg unmet => no seat change regardless):
  >=8 vetoes; executed delta total R vs base > 0 and placebo
  p < 0.10; paired year-block bootstrap vs base >= 0.90
  (batch-2 machinery, B=20000, seed 20261219); 2021+ executed
  delta >= 0; top trade <= 35% of total and ex-top3 total > 0;
  posterior (batch-2 prior N(0,0.15^2)) P2021 >= 0.60,
  n2021 >= 40, Pfull >= 0.90; complexity tax delta >= +8.5R;
  turnover <= 8/mo. Sensitivity variants only if primary passes,
  never selectable post hoc (none run unless it passes).

TRIAL B — temporal weighting in the stacker retrain challenger
(stacker-lane ledger +1; NOT Book #6's ledger/DSR family):
- Nightly shape: last 730d of local Coinbase 1h bars through
  2026-12-19 00:00 UTC, supervised frame as nightly (target =
  next close higher), exam = last 792 rows, train = the rest;
  HA10 matrix (muse_pick10) aligned to supervised rows.
  Champion 152's file is NOT loaded (Kass safer route): paired
  weighted-vs-unweighted control only, no crown possible.
- Arms, identical seeds (5 seeds, seed-averaged probabilities):
  control = Pick recipe minus SMOTE, unweighted; weighted = same
  + sample weights; reference (0 trials, not in paired test) =
  production Pick recipe with SMOTE, unweighted. SMOTE dropped
  in both paired arms: synthetic rows have no age.
- Weights: w = 0.5^(age_days/365), age from newest row of each
  training subset, normalized to mean 1, passed as sample_weight
  to the stacking classifier (base learners + LR final); scaler
  unweighted. 180d rejected in recalibration (ESS 65% confounds
  recency with less data; 365d ESS ~88%).
- Evaluation: 5-fold TimeSeriesSplit walk-forward on train
  (nightly convention) + 792h exam. Primary metric: paired
  log-loss difference (control - weighted; positive = weighted
  better) pooled over WF test segments + exam, 72h block
  bootstrap (B=20000, seed 20261220). Accuracy/precision
  reported, not gated.
- Bar for "better": bootstrap P(delta log-loss > 0) >= 0.90 AND
  seed-averaged exam accuracy >= control - 0.3pp AND full-train
  weight ESS >= 85% of n. Anything else = not better.

Run: PYTHONPATH=src .venv/bin/python -m book6.gemini_trials
Writes goals/.../hidden_files/next-model-design/
gemini-trials-2026-12-20.{json,md}; appends trial A to
data/book6/trial_ledger.json and trial B to the stacker-lane
ledger in the same hidden_files directory. No production, seat,
or champion changes.
"""
from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
import time
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from book6 import backtester as bt, data as bd, features as bf, rule
from book6.challenger2_longs import posterior_p_positive, year_block_bootstrap
from book6.challenger3 import Sim, crown_posterior, slice_stats, trade_stats
from book6.config import DESIGN_START, FEATURES_CORE, Book6Config

T0 = time.time()
ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = (ROOT.parent / "goals" / "tradingagent-muse-learning-trading-bot"
           / "hidden_files" / "next-model-design")
LEDGER = ROOT / "data" / "book6" / "trial_ledger.json"
STACKER_LEDGER = OUT_DIR / "stacker_trial_ledger.json"
WARMUP_START = "2017-01-01"
CORE23 = tuple(f for f in FEATURES_CORE if f not in ("cal_sin", "cal_cos"))
DI_MIN_REF = 30
DI_QUANTILE = 0.90
PLACEBO_B = 1000
PLACEBO_SEED = 20261220
HALF_LIFE_DAYS = 365.0
SEEDS = (42, 43, 44, 45, 46)
BOOT_B = 20000
BOOT_SEED = 20261220
G: dict = {}


def _ts(msg):
    print(f"[{time.time()-T0:7.1f}s] {msg}", flush=True)


def config_hash(config: dict) -> str:
    return hashlib.sha256(json.dumps(
        config, sort_keys=True, default=str).encode()).hexdigest()[:16]


# ------------------------------------------------------------- DI helpers
def _scale_fit(ref: np.ndarray):
    """Median impute + MinMax(-1,1) parameters from reference only."""
    med = np.nanmedian(ref, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    filled = np.where(np.isnan(ref), med, ref)
    lo, hi = filled.min(axis=0), filled.max(axis=0)
    return med, lo, hi


def _scale_apply(params, X: np.ndarray) -> np.ndarray:
    med, lo, hi = params
    filled = np.where(np.isnan(X), med, X)
    span = np.where(hi > lo, hi - lo, 1.0)
    return 2.0 * (filled - lo) / span - 1.0


def _pairwise(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    aa = (A * A).sum(axis=1)[:, None]
    bb = (B * B).sum(axis=1)[None, :]
    d2 = np.maximum(aa + bb - 2.0 * (A @ B.T), 0.0)
    return np.sqrt(d2)


def di_assess(ref_raw: np.ndarray, cand_raw: np.ndarray) -> dict:
    """DI of one candidate vs reference + reference LOO DI threshold."""
    params = _scale_fit(ref_raw)
    ref = _scale_apply(params, ref_raw)
    cand = _scale_apply(params, np.atleast_2d(cand_raw))
    D = _pairwise(ref, ref)
    n = len(ref)
    np.fill_diagonal(D, np.inf)
    loo_min = D.min(axis=1)
    # mean distance to others: diagonal was 0 before inf; recompute sum
    dbar = float((np.where(np.isinf(D), 0.0, D).sum(axis=1)
                  / (n - 1)).mean())
    ref_loo_di = loo_min / dbar
    d_cand = float(_pairwise(cand, ref).min())
    return {"di": d_cand / dbar, "dbar": dbar,
            "threshold": float(np.quantile(ref_loo_di, DI_QUANTILE)),
            "ref_loo_di_median": float(np.median(ref_loo_di))}


def expanding_di_veto(X: np.ndarray, min_ref: int = DI_MIN_REF) -> dict:
    """Causal expanding-reference DI veto over chronological candidates."""
    n = len(X)
    di = np.full(n, np.nan)
    thr = np.full(n, np.nan)
    veto = np.zeros(n, bool)
    for i in range(n):
        if i < min_ref:
            continue
        a = di_assess(X[:i], X[i])
        di[i], thr[i] = a["di"], a["threshold"]
        veto[i] = di[i] > thr[i]
    return {"di": di, "threshold": thr, "veto": veto,
            "eligible": np.arange(n) >= min_ref}


# ------------------------------------------------------- temporal helpers
def temporal_weights(times, half_life_days: float = HALF_LIFE_DAYS):
    """Exponential-decay weights, newest row age 0, mean normalized 1."""
    t = pd.to_datetime(pd.Series(list(times)))
    age_days = (t.max() - t).dt.total_seconds().to_numpy(float) / 86400.0
    w = 0.5 ** (age_days / half_life_days)
    return w / w.mean()


def weight_ess_frac(w) -> float:
    w = np.asarray(w, float)
    return float((w.sum() ** 2 / (w * w).sum()) / len(w))


def _logloss_obs(y, p):
    p = np.clip(np.asarray(p, float), 1e-15, 1 - 1e-15)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def block_bootstrap_logloss(segments, block: int = 72,
                            b: int = BOOT_B, seed: int = BOOT_SEED) -> dict:
    """segments: list of (y, p_control, p_weighted) chronological.
    Delta = mean per-obs log-loss(control) - log-loss(weighted)."""
    blocks = []
    for y, pc, pw in segments:
        d = _logloss_obs(y, pc) - _logloss_obs(y, pw)
        for s in range(0, len(d), block):
            seg = d[s:s + block]
            blocks.append((float(seg.sum()), len(seg)))
    sums = np.array([x[0] for x in blocks])
    ns = np.array([x[1] for x in blocks], float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(blocks), size=(b, len(blocks)))
    boot = sums[idx].sum(axis=1) / ns[idx].sum(axis=1)
    return {"delta_logloss": float(sums.sum() / ns.sum()),
            "n_obs": int(ns.sum()), "n_blocks": len(blocks),
            "block_hours": block, "boot_b": b, "boot_seed": seed,
            "p_delta_gt0": float((boot > 0).mean()),
            "ci95": [float(np.percentile(boot, 2.5)),
                     float(np.percentile(boot, 97.5))]}


# ---------------------------------------------------------------- trial A
def _sig_frame(times, aux, dev_bars):
    times = list(times)
    return pd.DataFrame({
        "t_idx": dev_bars.index.get_indexer(pd.DatetimeIndex(times)),
        "side": np.ones(len(times), int),
        "sigma": aux["sigma24_har"].loc[times].to_numpy(float),
        "trail_dist": 2.0 * aux["atr"].loc[times].to_numpy(float),
        "stale_hours": np.full(len(times), 96.0),
        "size_frac": np.ones(len(times)),
        "risk_per_r": np.full(len(times), 0.005),
        "r_frac_override": np.full(len(times), np.nan),
        "sig_idx": np.arange(len(times))})


def _placebo_task(draw_seed: int) -> float:
    rng = np.random.default_rng(draw_seed)
    veto = np.zeros(G["n_cand"], bool)
    for year, idxs in G["eligible_by_year"].items():
        k = G["veto_count_by_year"].get(year, 0)
        if k:
            veto[rng.choice(idxs, size=k, replace=False)] = True
    kept = G["cand_times"][~veto]
    trades, _ = Sim(G["dev_bars"], G["cfg"]).run(
        _sig_frame(kept, G["aux"], G["dev_bars"]))
    return float(trades["r_multiple"].sum()) if len(trades) else 0.0


def run_trial_a() -> dict:
    manifest = json.loads((ROOT / "data" / "book6" / "manifest.json")
                          .read_text())
    lockbox_start = pd.Timestamp(manifest["lockbox_start"])
    bars_all = bd.load_bars()
    dev_bars, _ = bd.lockbox_split(
        bars_all[bars_all.index >= DESIGN_START], lockbox_start)
    warm_bars, _ = bd.lockbox_split(
        bars_all[bars_all.index >= WARMUP_START], lockbox_start)
    del bars_all
    dvol = bd.load_dvol()
    feats_all = bf.build_features(warm_bars, dvol=dvol)
    feats = feats_all[(feats_all.index >= DESIGN_START)
                      & (feats_all.index < lockbox_start)]
    assert feats.index.max() < lockbox_start
    assert dev_bars.index.max() < lockbox_start
    aux = bt.aux_from_features(feats)
    cfg = replace(Book6Config(), allow_shorts=False)

    signals = rule.trend_signals(feats, rule.RuleParams())
    long_pos = np.where(signals["side"].to_numpy() == 1)[0]
    assert len(long_pos) == 460, len(long_pos)
    cand_times = feats.index[long_pos]
    X = feats[list(CORE23)].to_numpy(float)[long_pos]
    assert len(CORE23) == 23

    # count-only sanity (0 trials)
    res = expanding_di_veto(X)
    veto, eligible = res["veto"], res["eligible"]
    years = cand_times.year.to_numpy()
    veto_by_year = {int(y): int(veto[years == y].sum())
                    for y in sorted(set(years.tolist()))}
    elig_by_year = {int(y): int(eligible[years == y].sum())
                    for y in sorted(set(years.tolist()))}
    rate = float(veto[eligible].mean())
    _ts(f"A sanity: candidates={len(X)} eligible={int(eligible.sum())} "
        f"vetoes={int(veto.sum())} eligible veto rate={rate:.3f} "
        f"by year veto={veto_by_year} eligible={elig_by_year}")
    if not (0.08 <= rate <= 0.15):
        _ts("WARNING: veto rate outside 8-15% sanity band — "
            "definition/bug check required, spec unchanged")

    # base sequential + Sim validation vs real backtester
    base_trades, base_blocked = Sim(dev_bars, cfg).run(
        _sig_frame(cand_times, aux, dev_bars))
    dec = pd.DataFrame({"side": np.ones(len(cand_times), int)},
                       index=cand_times)
    real = bt.run_backtest(dev_bars, dec, cfg, aux=aux).trades
    sim_total = float(base_trades["r_multiple"].sum())
    real_total = float(real["r_multiple"].sum())
    _ts(f"A base: Sim n={len(base_trades)} total={sim_total:.4f}R; "
        f"run_backtest n={len(real)} total={real_total:.4f}R")
    assert len(base_trades) == len(real) == 154
    assert abs(sim_total - real_total) < 1e-6, (sim_total, real_total)
    assert abs(sim_total - 46.81) < 0.1, sim_total

    kept_times = cand_times[~veto]
    di_trades, di_blocked = Sim(dev_bars, cfg).run(
        _sig_frame(kept_times, aux, dev_bars))
    di_total = float(di_trades["r_multiple"].sum()) if len(di_trades) else 0.0
    delta = di_total - sim_total
    _ts(f"A DI arm: n={len(di_trades)} total={di_total:.4f}R "
        f"delta vs base={delta:+.4f}R")

    # vetoed candidate standalone label R (Sim single-signal)
    sim = Sim(dev_bars, cfg)
    veto_label_r = []
    for t in cand_times[veto]:
        tr, _ = sim.run(_sig_frame([t], aux, dev_bars))
        veto_label_r.append(float(tr["r_multiple"].iloc[0])
                            if len(tr) else None)

    # mandatory stratified placebo (0 extra trials)
    G.update(dev_bars=dev_bars, aux=aux, cfg=cfg, n_cand=len(X),
             cand_times=cand_times,
             eligible_by_year={int(y): np.where(eligible & (years == y))[0]
                               for y in sorted(set(years.tolist()))},
             veto_count_by_year=veto_by_year)
    with mp.get_context("fork").Pool(4) as pool:
        placebo_totals = pool.map(
            _placebo_task, [PLACEBO_SEED + i for i in range(PLACEBO_B)])
    placebo_totals = np.asarray(placebo_totals, float)
    p_placebo = float((1 + int((placebo_totals >= di_total).sum()))
                      / (PLACEBO_B + 1))
    _ts(f"A placebo: mean={placebo_totals.mean():.3f}R "
        f"p={p_placebo:.4f}")

    boot = year_block_bootstrap(di_trades, base_trades)
    stats = slice_stats(di_trades)
    base_stats = slice_stats(base_trades)
    dev_months = (feats.index.max() - feats.index.min()).days / 30.4375
    delta_2021 = (stats["from2021"]["total_r"]
                  - base_stats["from2021"]["total_r"])
    post_full = posterior_p_positive(
        di_trades["r_multiple"].to_numpy(float))
    r21 = di_trades[pd.to_datetime(di_trades["decision_time"])
                    >= "2021-01-01"]["r_multiple"].to_numpy(float)
    post_2021 = posterior_p_positive(r21)
    legs = {
        "vetoes_ge_8": bool(veto.sum() >= 8),
        "delta_gt_0_and_placebo_p_lt_0.10": bool(delta > 0
                                                 and p_placebo < 0.10),
        "year_boot_ge_0.90": bool(boot["boot_share_gt0"] >= 0.90),
        "delta_2021_ge_0": bool(delta_2021 >= 0),
        "top_le_35_and_ex_top3_gt_0": bool(
            stats["full"]["top_share"] is not None
            and stats["full"]["top_share"] <= 0.35
            and stats["full"]["ex_top3_total_r"] > 0),
        "posterior_gates": bool(post_2021["p_positive"] >= 0.60
                                and len(r21) >= 40
                                and post_full["p_positive"] >= 0.90),
        "complexity_delta_ge_8.5R": bool(delta >= 8.5),
        "turnover_le_8_per_month": bool(
            len(di_trades) / dev_months <= 8),
        "recorder_30d_95pct": False,
    }
    config = {"batch": "gemini-trials-2026-12-20", "trial": "A_di_veto",
              "features": list(CORE23), "min_ref": DI_MIN_REF,
              "threshold": "q90 reference LOO DI",
              "reference": "causal expanding base long candidates",
              "scaling": "median impute + MinMax(-1,1) fit reference, "
                         "no clip",
              "rule": asdict(rule.RuleParams()), "fee": cfg.fee,
              "longonly": True, "risk_per_r": 0.005,
              "dev": [str(feats.index.min()), str(feats.index.max())],
              "lockbox_start": str(lockbox_start),
              "placebo_b": PLACEBO_B, "placebo_seed": PLACEBO_SEED}
    return {
        "config": config, "config_hash": config_hash(config),
        "n_candidates": int(len(X)), "n_eligible": int(eligible.sum()),
        "n_vetoes": int(veto.sum()), "eligible_veto_rate": rate,
        "veto_by_year": veto_by_year, "eligible_by_year": elig_by_year,
        "vetoed_times": [str(t) for t in cand_times[veto]],
        "vetoed_di": [float(x) for x in res["di"][veto]],
        "vetoed_threshold": [float(x) for x in res["threshold"][veto]],
        "vetoed_label_r": veto_label_r,
        "label_delta_r": float(-sum(r for r in veto_label_r
                                     if r is not None)),
        "base": {"stats": base_stats, "blocked": base_blocked,
                 "sim_vs_backtester_total_diff": sim_total - real_total},
        "di_arm": {"stats": stats, "blocked": di_blocked,
                   "turnover_per_month": len(di_trades) / dev_months},
        "delta_total_r": delta, "delta_2021_total_r": float(delta_2021),
        "placebo": {"b": PLACEBO_B, "seed": PLACEBO_SEED,
                    "mean_total_r": float(placebo_totals.mean()),
                    "sd_total_r": float(placebo_totals.std(ddof=1)),
                    "p_value": p_placebo},
        "year_boot_vs_base": boot,
        "posterior_full": post_full, "posterior_2021": post_2021,
        "crown_posterior_full": crown_posterior(
            di_trades["r_multiple"].to_numpy(float)),
        "crown_posterior_2021": crown_posterior(r21),
        "bar_legs": legs,
        "statistical_bar_pass": bool(all(
            v for k, v in legs.items() if k != "recorder_30d_95pct")),
        "crown_eligible": False,
        "crown_note": "recorder leg unmet; no seat change regardless",
    }


# ---------------------------------------------------------------- trial B
def _pick_pipe(seed: int, smote: bool):
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from models.muse_pick import build_pick_pipeline
    pipe = build_pick_pipeline(seed)
    if smote:
        return pipe
    from sklearn.pipeline import Pipeline
    steps = dict(pipe.steps)
    return Pipeline([("scaler", steps["scaler"]),
                     ("stack", steps["stack"])])


def _fit_predict_arm(arm: str, Xtr, ytr, Xte, seed: int):
    pipe = _pick_pipe(seed, smote=(arm == "reference_smote"))
    if arm == "weighted":
        w = temporal_weights(Xtr.index)
        pipe.fit(Xtr, ytr, stack__sample_weight=w)
    else:
        pipe.fit(Xtr, ytr)
    return pipe.predict_proba(Xte)[:, 1]


def _arm_task(task):
    arm, seed, Xtr, ytr, Xte = task
    return arm, seed, _fit_predict_arm(arm, Xtr, ytr, Xte, seed)


def _metrics(y, p):
    from sklearn.metrics import accuracy_score, precision_score
    pred = (np.asarray(p) >= 0.5).astype(int)
    return {"accuracy": float(accuracy_score(y, pred)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "logloss": float(_logloss_obs(y, p).mean()),
            "n": int(len(y)), "pos_rate": float(np.mean(y)),
            "pred_pos_rate": float(pred.mean())}


def run_trial_b() -> dict:
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from features.technical_indicators import make_supervised
    from models.muse_pick10 import HA_COLUMNS, build_ha_matrix
    from sklearn.model_selection import TimeSeriesSplit

    bars = bd.load_bars()
    bars = bars[bars.index <= "2026-12-19 00:00:00"].tail(730 * 24)
    df = bars[["open", "high", "low", "close", "volume"]].copy()
    assert not df.isna().any().any(), "gap/NaN bars in stacker window"
    sup = make_supervised(df.copy())
    split = len(sup) - 792
    train_sup, hold_sup = sup.iloc[:split], sup.iloc[split:]
    ha = build_ha_matrix(df)
    Htr = ha.reindex(train_sup.index)[HA_COLUMNS]
    Hhold = ha.reindex(hold_sup.index)[HA_COLUMNS]
    ytr = train_sup["target"].astype(int)
    yhold = hold_sup["target"].astype(int)
    assert not Htr.isna().any().any() and not Hhold.isna().any().any()
    _ts(f"B data: bars {df.index.min()}..{df.index.max()} "
        f"train n={len(Htr)} ({Htr.index.min()}..{Htr.index.max()}) "
        f"exam n={len(Hhold)} ({Hhold.index.min()}..{Hhold.index.max()}) "
        f"y pos train={ytr.mean():.4f} exam={yhold.mean():.4f}")

    arms = ("control", "weighted", "reference_smote")
    # walk-forward folds on train
    tss = TimeSeriesSplit(n_splits=5)
    folds = list(tss.split(Htr))
    tasks, task_meta = [], []
    for fi, (tr_idx, te_idx) in enumerate(folds):
        for arm in arms:
            for seed in SEEDS:
                tasks.append((arm, seed, Htr.iloc[tr_idx], ytr.iloc[tr_idx],
                              Htr.iloc[te_idx]))
                task_meta.append(("wf", fi))
    for arm in arms:
        for seed in SEEDS:
            tasks.append((arm, seed, Htr, ytr, Hhold))
            task_meta.append(("exam", -1))
    _ts(f"B fitting {len(tasks)} pipelines "
        f"({len(folds)} WF folds + exam, 3 arms x {len(SEEDS)} seeds)")
    # Sequential fits: inside an mp Pool, joblib forces n_jobs=1 and
    # 90 pipelines did not finish in 9.5 min (SIGTERM, 2026-12-20);
    # in-process, the recipe's n_jobs=-1 uses all cores. Each task's
    # predictions are cached so an interruption loses nothing and a
    # rerun of the identical frozen config reuses them.
    import pickle
    cache = OUT_DIR / "gemini-trials-cache"
    cache.mkdir(parents=True, exist_ok=True)
    fitted = []
    for (kind, fi), task in zip(task_meta, tasks):
        arm, seed = task[0], task[1]
        cf = cache / f"{kind}{fi}_{arm}_{seed}.pkl"
        if cf.exists():
            fitted.append((arm, seed, pickle.loads(cf.read_bytes())))
            continue
        out = _arm_task(task)
        cf.write_bytes(pickle.dumps(out[2]))
        fitted.append(out)
        _ts(f"B fit {kind}{fi} {arm} seed={seed} done "
            f"({len(fitted)}/{len(tasks)})")
    # seed-averaged probabilities per segment/arm + per-seed exam acc
    seg_probs: dict = {}
    seed_exam_acc: dict = {a: [] for a in arms}
    for (kind, fi), (arm, seed, p) in zip(task_meta, fitted):
        seg_probs.setdefault((kind, fi, arm), []).append(p)
        if kind == "exam":
            seed_exam_acc[arm].append(
                float(((p >= 0.5).astype(int) == yhold.to_numpy()).mean()))
    avg = {k: np.mean(v, axis=0) for k, v in seg_probs.items()}

    wf_segments, wf_metrics = [], {a: [] for a in arms}
    for fi, (tr_idx, te_idx) in enumerate(folds):
        yte = ytr.iloc[te_idx].to_numpy()
        wf_segments.append((yte, avg[("wf", fi, "control")],
                            avg[("wf", fi, "weighted")]))
        for arm in arms:
            wf_metrics[arm].append(_metrics(yte, avg[("wf", fi, arm)]))
    exam_metrics = {a: _metrics(yhold.to_numpy(), avg[("exam", -1, a)])
                    for a in arms}
    boot = block_bootstrap_logloss(
        wf_segments + [(yhold.to_numpy(), avg[("exam", -1, "control")],
                        avg[("exam", -1, "weighted")])])
    boot_wf = block_bootstrap_logloss(wf_segments)
    boot_exam = block_bootstrap_logloss(
        [(yhold.to_numpy(), avg[("exam", -1, "control")],
          avg[("exam", -1, "weighted")])])
    w_full = temporal_weights(Htr.index)
    ess = weight_ess_frac(w_full)
    pred_c = (avg[("exam", -1, "control")] >= 0.5).astype(int)
    pred_w = (avg[("exam", -1, "weighted")] >= 0.5).astype(int)
    discordant = {"control_only_correct": int(
                      ((pred_c == yhold.to_numpy())
                       & (pred_w != yhold.to_numpy())).sum()),
                  "weighted_only_correct": int(
                      ((pred_w == yhold.to_numpy())
                       & (pred_c != yhold.to_numpy())).sum())}
    legs = {
        "boot_p_delta_gt0_ge_0.90": bool(boot["p_delta_gt0"] >= 0.90),
        "exam_acc_ge_control_minus_0.3pp": bool(
            exam_metrics["weighted"]["accuracy"]
            >= exam_metrics["control"]["accuracy"] - 0.003),
        "ess_ge_85pct": bool(ess >= 0.85),
    }
    config = {"batch": "gemini-trials-2026-12-20",
              "trial": "B_temporal_weighting_stacker",
              "half_life_days": HALF_LIFE_DAYS, "seeds": list(SEEDS),
              "recipe": "Pick HA10, SMOTE dropped both paired arms",
              "window": [str(df.index.min()), str(df.index.max())],
              "train": [str(Htr.index.min()), str(Htr.index.max())],
              "exam": [str(Hhold.index.min()), str(Hhold.index.max())],
              "wf_folds": 5, "primary": "paired log-loss, 72h block boot"}
    return {
        "config": config, "config_hash": config_hash(config),
        "n_train": int(len(Htr)), "n_exam": int(len(Hhold)),
        "ess_frac_full_train": ess,
        "weight_oldest_over_newest": float(w_full.min() / w_full.max()),
        "wf_fold_metrics": wf_metrics,
        "wf_mean_accuracy": {a: float(np.mean(
            [m["accuracy"] for m in wf_metrics[a]])) for a in arms},
        "wf_mean_logloss": {a: float(np.mean(
            [m["logloss"] for m in wf_metrics[a]])) for a in arms},
        "exam_metrics": exam_metrics,
        "seed_exam_accuracy": seed_exam_acc,
        "exam_discordant": discordant,
        "boot_pooled": boot, "boot_wf_only": boot_wf,
        "boot_exam_only": boot_exam,
        "bar_legs": legs, "better": bool(all(legs.values())),
        "crown_eligible": False,
        "crown_note": "champion 152 not loaded (safer route); "
                      "better/not vs control only, no crown/seat change",
    }


# ------------------------------------------------------------------- main
def _append_ledger(path: Path, description: str, config: dict,
                   metrics: dict) -> int:
    entries = json.loads(path.read_text()) if path.exists() else []
    h = config_hash(config)
    for e in entries:
        if e.get("config_hash") == h:
            _ts(f"ledger skip (already recorded): {description}")
            return e["trial_id"]
    entry = {"trial_id": (max(e["trial_id"] for e in entries) + 1
                          if entries else 1),
             "ts_utc": datetime.now(timezone.utc).isoformat(),
             "description": description, "config": config,
             "config_hash": h, "metrics": metrics}
    entries.append(entry)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(entries, indent=1, default=str))
    tmp.replace(path)
    return entry["trial_id"]


def main() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    a = run_trial_a()
    _ts(f"A done: vetoes={a['n_vetoes']} delta={a['delta_total_r']:+.3f}R "
        f"placebo p={a['placebo']['p_value']:.4f} "
        f"bar={a['statistical_bar_pass']}")
    # Persist + count A immediately: a B failure must not lose a
    # completed, counted trial (2026-12-20 SIGTERM lesson).
    (OUT_DIR / "gemini-trial-a-2026-12-20.json").write_text(
        json.dumps(a, indent=1, default=str))
    a_id = _append_ledger(
        LEDGER, "gemini A DI veto q90 causal expanding core23 sequential",
        a["config"],
        {"n_vetoes": a["n_vetoes"], "delta_total_r": a["delta_total_r"],
         "placebo_p": a["placebo"]["p_value"],
         "di_total_r": a["di_arm"]["stats"]["full"]["total_r"],
         "base_total_r": a["base"]["stats"]["full"]["total_r"],
         "statistical_bar_pass": a["statistical_bar_pass"],
         "crown_eligible": False})
    _ts(f"A ledger id={a_id}")
    b = run_trial_b()
    _ts(f"B done: delta logloss={b['boot_pooled']['delta_logloss']:+.6f} "
        f"P={b['boot_pooled']['p_delta_gt0']:.3f} better={b['better']}")
    b_id = _append_ledger(
        STACKER_LEDGER,
        "gemini B temporal weighting half-life 365d HA10 Pick no-SMOTE paired",
        b["config"],
        {"delta_logloss": b["boot_pooled"]["delta_logloss"],
         "p_delta_gt0": b["boot_pooled"]["p_delta_gt0"],
         "exam_acc_control": b["exam_metrics"]["control"]["accuracy"],
         "exam_acc_weighted": b["exam_metrics"]["weighted"]["accuracy"],
         "better": b["better"], "crown_eligible": False})
    results = {"date": "2026-12-20", "trial_a": a, "trial_b": b,
               "ledger": {"book6_trial_id": a_id,
                          "stacker_lane_trial_id": b_id,
                          "book6_count": len(json.loads(
                              LEDGER.read_text()))}}
    out_json = OUT_DIR / "gemini-trials-2026-12-20.json"
    out_json.write_text(json.dumps(results, indent=1, default=str))
    _ts(f"wrote {out_json} ledger A={a_id} B(stacker)={b_id}")
    return results


if __name__ == "__main__":
    main()

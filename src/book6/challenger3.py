"""Book #6 batch 3 — PRE-REGISTERED 2026-12-19 before any batch-3
evaluation. Spec: claude-round5-converged-2026-12-19.md (hidden_files/
next-model-design/). Ledger 47 at start; batch 3 <=6 trials (<=53),
conditional extras <=55. No production/seated changes; shorts shadow /
probation criteria only. Dev decisions 2018-01-01..2026-06-18 18:00
UTC, lockbox from 2026-06-19 sliced off before any computation and
never read (2017 warmup for causal features). Washout exclusion date
2026-12-18 is AFTER dev end / inside lockbox, so no dev bar can be
that event; the exclusion is nevertheless applied by date filter to
washout signals and stated in results.

SPEC HASH: each trial config dict below is hashed (sha256[:16] of
canonical JSON) and printed/written before its evaluation runs; the
ledger entry carries the same hash. Free pre-gates P0-P5 run first
(0 trials). P0 decision table and P2 gate are applied literally:
placebo-adj 2021+ <=0 freezes T1-T3 (not counted); P2 non-monotone or
sign-unstable gates off T2/T3 (not counted).

Frozen interpretations where the converged doc was ambiguous:
- Common long evaluation = batch-2 protocol: CPCV 66 splits (12
  groups k=2, purge 20 / embargo 28 decision bars), 11 paths, path 0
  diagnostics, long-only, fees 0.15%/side, seated exit stack
  (1R=max(sigma24 HAR,2%), risk 0.5%/R, BE+0.30% at +1R, trail past
  +2R, pyramid +1R/+2R, stale 96h<+0.5R, cooldown 12h, breaker
  3-in-72h->24h, rt cap 15/mo). Posterior prior SD 0.15R (crown v3
  full-sample leg uses sd 1.6 likelihood scale note: we report both
  the batch-2 posterior (trade sd) and crown-v3 posterior with
  likelihood sd fixed 1.6R, prior mean 0.15R? NO — crown text
  '(sd1.6 prior.15)' frozen as: likelihood sd per trade = 1.6R,
  prior N(0, 0.15^2). Gates use crown-v3 posterior.)
- Paired bootstrap: year-block (calendar years present, B=20000,
  seed 20261219) on path-0 total-R diff vs ungated base path 0,
  exactly batch-2 machinery. '2021+ paired d' = (variant 2021+ total
  R - base 2021+ total R)/base 2021+ n, in R/trade.
- Fast simulator: event-driven replica of book6.backtester with
  per-signal trail-distance/stale overrides; validated EXACTLY
  (trade R to 1e-9) against the real backtester on base full-dev,
  base path-0 splits, uniform trail/stale overrides, and shorts S0
  before any batch-3 number is trusted. Sanity gate: ungated base
  path0 must reproduce +45.66R n=155 and 2021+ +0.148R n=95
  (batch2-longs.md) or the run stops.
- P0: base = full-dev sequential ungated base longs (single
  timeline; quarter entry counts are then well defined). Placebo:
  1000 draws, per calendar quarter sample the same number of entry
  times as base EXECUTED entries that quarter, uniformly without
  replacement from that quarter's 6h decision rows, identical exit
  stack/aux-at-entry/blocking. Placebo-adj exp = base exp - mean
  placebo exp, full and 2021+ (2021+ placebo exp over placebo trades
  with entry >=2021-01-01). p = (1+#{placebo total>=base total})/
  1001, full and 2021+. Exposure-matched B&H: long BTC only while
  base position open (hourly close-to-close, entry/exit at trade
  fill prices), scaled to base mean gross exposure fraction of
  equity; reported as total return % and R-equivalent at 0.5%/R.
- P1: long trend-ON decision rows (EMA alignment long) vs all rows;
  24-bar forward drift % = close_{T+24}/close_T-1 (aux_close);
  vol tercile = rv168_pct pooled-dev tercile cutoffs; ATR% =
  aux_atr/aux_close; fee-in-R = 0.0030/aux_r_frac (round trip).
- P2: predicted lifetime q50 from trend-card duration model
  (HistGB quantile, trend-card features) CPCV purge40/embargo28,
  path-0 predictions; base-long candidates only; realized R =
  candidate label R (batch-2 labels, non-truncated); tercile cutoffs
  pooled over path-0 base-long candidates; eras pre-2021 / 2021+;
  Jonckheere-Terpstra increasing alternative, permutation p (2000,
  seed fixed). Unlock T2/T3 iff tercile mean R is monotone (either
  direction) in BOTH eras with the SAME direction.
- P3: washout eligibility/signature as T4; forward returns 24/72/
  168h from signature-bar close and from eligible-bar close.
- P4: funnel 298 mirrored shorts -> bear gate -> hurdle>=4 -> S0
  trades, plus hurdle>=3 counts (descriptive), blocked reasons.
- P5: A+meta-longonly refit per CPCV split exactly stage-4
  (binary gate, base pool long+short train, 12% coverage threshold,
  execute passing longs), path 0; paired vs base path 0 (year-block
  boot, DD in cumulative R, concentration). Confirm n2021+.
- T1 tilt-on-base: per split, train = LOOSE-pool LONG candidates in
  train positions, non-truncated, label-overlap-dropped vs test
  intervals; X_base 28 features; target winsorized R clip(-4,+4);
  ridge+ET 5-seed bag (meta machinery); sample weight =
  uniqueness * 0.5**(age_years/3), age from latest train candidate
  time. Score base-pool test long candidates. Rank reference =
  base long candidates in trailing 3y before the split's earliest
  test decision time, scored by the same split model; m=0.75+
  0.5*rank_pct. Executed R scaled by m (batch-2 exactness argument;
  exposure-cap potential-binding counted). Rank-IC: Spearman(pred,
  realized label R) on path-0 base test long candidates pooled;
  null = permute realized R within calendar year, 2000 draws.
  Bar: full paired boot>=0.90; 2021+ paired d>=0; top<=35%;
  rank-IC>0 null p<0.10.
- T2 trail: duration q50 per split (train trend-ON rows outside
  test groups with purge40/embargo28 around test groups; HistGB
  quantile q50 trend-card spec); tercile cutoffs from q50 preds on
  train base-long candidates; trail distance at entry =
  {low:2.5,mid:3.0,high:4.0} x ATR24(1h, sampled T-1h).
  'Tighten-only' frozen as ratchet-only (stop never loosens once
  set; multipliers are wider than seated 2.0xATR14 — stated).
  Bar: boot>=0.90 and 2021+ paired d>=-0.02R.
- T3 time-stop: stale_hours = clip(1.5*q50*6, 48, 96), stale_r=0.5,
  same q50/cutoffs as T2. Same bar. Combine T2+T3 = extra trial
  only if both pass their bars.
- T4 washout 1h: hourly bars dev; depth=(168h rolling high - close)
  /ATR24(1h) at bar close; eligibility depth >= 90th pct of depth
  over trailing 3y (rolling, min 1y warmup within warm+dev bars);
  signature at bar t (close): Stoch %K(14) <20 at t-1 crossing up
  through %D(3) at t (K_t>D_t and K_{t-1}<=D_{t-1}, K_t<20 frozen
  reading: 'Stoch%K<20 cross up %D' = K below 20 while crossing),
  volume z168 = (vol-mean168)/sd168 > 0.8 at t, HA 1h flip to green
  within [t-2, t] (HA close>HA open at flip bar, <= before).
  Entry next 1h bar open, long-only, seated exit stack, risk
  0.25%/R, one position, cooldown 24h, rt cap 15/mo, aux sigma/ATR
  from last decision row <= entry (causal). Exclude entries on
  2026-12-18 (none in dev; see header). Full-dev sequential (1h
  clock has no CPCV precedent; stated). Bar: n>=30; placebo-adj
  exp>=+0.10R vs random eligible entries (1000 draws, same signal
  count from eligible bars, identical exits); drift-matched p<0.10
  (1000 draws, eligible entries matched by calendar-quarter signal
  counts); P(full)>=0.80 (crown posterior); ex-top3 total>0;
  top<=35%. n<30 = logged dataset, still counted as the trial run
  (spec: 'n<30 logged dataset' — evaluation was run).
  Fast-exit extra (stale 36h, else identical) only if P3 signature
  72h forward drift mean>0 AND T4 expectancy<=0.
- T5 shorts E slow-daily: UTC daily bars from 1h (warm+dev);
  signal day d close < min close of prior 100 days (strict, prior
  excludes d); entry next daily open short; exit: daily close >
  max close prior 20 days -> exit next daily open; stop entry+
  3*ATR14(daily, Wilder, at signal day), intrabar high>=stop fills
  stop (open if gapped above), stop checked before close-exit
  same day; no pyramid/BE/trail; risk 0.25% (1R=stop distance);
  one position; fees 0.15%/side; force-close at dev end.
  Bear episodes = batch-2 merged bear-gate episodes (6); episode
  positive iff trades entering in episode total R>0 (no trades =
  not positive). LOEO over episode buckets incl. 'outside' bucket
  if it has trades. Placebo: 1000 draws same signal count from dev
  daily bars with ATR available, identical exits, p on total R.
  Bar: >=8 trades; positive >=4/6 episodes; LOEO total>0 all;
  placebo p<0.10. Pass = probation only, -1% equity/yr cap noted.
- T6 shorts A: S0 exactly (bear gate, mirrored rule, 0.5 size,
  exposure cap 37.5%, pyramid (1.0,), full-dev) with fee hurdle
  ATR24/close/0.0030 >= 3 instead of >=4. R_short = r_multiple/0.5.
  Placebo gate+hurdle>=3 matched, 1000 draws, p on total R.
  Bar: exp R_short>0; placebo p<0.10; ex-top3 total>=0.
- Crown v3 per trial: P2021>=0.60 & n2021>=40 & Pfull>=0.90 (crown
  posterior above); paired dR vs seated (A+meta-longonly path0 for
  longs; for T4/T5/T6 paired leg marked N/A-different-clock and
  crown fails on recorder leg anyway) year-boot>=0.90; top<=35% &
  ex-top3>0; placebo/null p<0.10; >=30d recorder >=95% fidelity
  (none exists -> FAIL for every trial, stated); complexity note.
  NO seat change in this run regardless.
"""
from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
import pickle
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from book6 import backtester as bt
from book6 import cpcv, data as bd, features as bf, meta, rule
from book6.challenger2_longs import (posterior_p_positive,
                                     year_block_bootstrap)
from book6.config import (DESIGN_START, FEATURES_CORE, FEATURES_GATED,
                          Book6Config)
from book6.stage3 import pool_paths, summarize_trades
from book6.stage4 import _test_candidates, _train_candidates

T0 = time.time()
ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = (ROOT.parent / "goals" / "tradingagent-muse-learning-trading-bot"
           / "hidden_files" / "next-model-design")
CACHE = OUT_DIR / "batch3-cache"
LEDGER = ROOT / "data" / "book6" / "trial_ledger.json"
WARMUP_START = "2017-01-01"
_NORM = NormalDist()
G: dict = {}


def _ts(msg):
    print(f"[{time.time()-T0:7.1f}s] {msg}", flush=True)


def config_hash(config: dict) -> str:
    return hashlib.sha256(json.dumps(
        config, sort_keys=True, default=str).encode()).hexdigest()[:16]


def crown_posterior(r, prior_sd=0.15, lik_sd=1.6) -> dict:
    """Crown v3: prior N(0,0.15^2), per-trade likelihood sd 1.6R."""
    r = np.asarray(r, float)
    n = len(r)
    if n == 0:
        return {"n": 0, "mean_r": None, "p_positive": None}
    se = lik_sd / math.sqrt(n)
    pv, lv = prior_sd ** 2, se ** 2
    post_var = 1.0 / (1.0 / pv + 1.0 / lv)
    post_mean = post_var * (float(r.mean()) / lv)
    return {"n": int(n), "mean_r": float(r.mean()),
            "post_mean_r": float(post_mean),
            "post_sd_r": float(math.sqrt(post_var)),
            "p_positive": float(_NORM.cdf(post_mean / math.sqrt(post_var)))}


def trade_stats(r) -> dict:
    r = np.asarray(r, float)
    if len(r) == 0:
        return {"n": 0, "total_r": 0.0, "exp_r": None, "top_share": None,
                "ex_top3_total_r": 0.0, "ex_top3_exp_r": None,
                "max_dd_r": 0.0, "win_rate": None}
    srt = np.sort(r)[::-1]
    cum = np.concatenate([[0.0], np.cumsum(r)])
    return {"n": int(len(r)), "total_r": float(r.sum()),
            "exp_r": float(r.mean()),
            "sd_r": float(r.std(ddof=1)) if len(r) > 1 else None,
            "win_rate": float((r > 0).mean()),
            "top_trade_r": float(srt[0]),
            "top_share": float(srt[0] / r.sum()) if r.sum() > 0 else None,
            "ex_top3_total_r": float(r.sum() - srt[:3].sum()),
            "ex_top3_exp_r": float((r.sum() - srt[:3].sum())
                                   / max(len(r) - 3, 1)),
            "max_dd_r": float((cum - np.maximum.accumulate(cum)).min())}


def slice_stats(trades: pd.DataFrame) -> dict:
    """Full + 2021+ stats from a trades frame with decision_time/r."""
    if trades is None or len(trades) == 0:
        empty = trade_stats([])
        return {"full": empty, "from2021": trade_stats([]),
                "posterior_full": posterior_p_positive([]),
                "posterior_2021": posterior_p_positive([]),
                "crown_posterior_full": crown_posterior([]),
                "crown_posterior_2021": crown_posterior([])}
    r = trades["r_multiple"].to_numpy(float)
    m21 = (pd.to_datetime(trades["decision_time"])
           >= "2021-01-01").to_numpy()
    return {"full": trade_stats(r), "from2021": trade_stats(r[m21]),
            "posterior_full": posterior_p_positive(r),
            "posterior_2021": posterior_p_positive(r[m21]),
            "crown_posterior_full": crown_posterior(r),
            "crown_posterior_2021": crown_posterior(r[m21])}


# ------------------------------------------------------------- simulator
class Sim:
    """Event-driven replica of bt.run_backtest (see docstring).
    Signals: arrays t_idx (bar index), side, sigma, trail_dist
    (price units), stale_hours, size_frac, risk_per_r, r_frac_override
    (nan = max(sigma, floor))."""

    def __init__(self, bars: pd.DataFrame, cfg: Book6Config):
        self.times = bars.index
        self.op = bars["open"].to_numpy(float)
        self.hi = bars["high"].to_numpy(float)
        self.lo = bars["low"].to_numpy(float)
        self.cl = bars["close"].to_numpy(float)
        self.gap = (bars["is_gap"].to_numpy(bool)
                    if "is_gap" in bars.columns
                    else np.isnan(self.op))
        self.cfg = cfg
        key = (len(bars), str(bars.index[0]), str(bars.index[-1]))
        if Sim._cache_key != key:
            Sim._cache_key = key
            Sim._hour = bars.index.hour.to_numpy()
            Sim._month = np.array([t.strftime("%Y-%m")
                                   for t in bars.index])
        self.hour = Sim._hour
        self.month = Sim._month

    _cache_key = None
    _hour = None
    _month = None

    def run(self, sig: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        cfg = self.cfg
        cash = cfg.initial_equity
        cooldown_until = {1: None, -1: None}
        stopouts: list = []
        breaker_until = None
        rt: dict = {}
        trades, blocked = [], {}
        # position state for blocking decisions
        pos_exit_idx, pos_exit_stale = -1, False

        def block(reason):
            blocked[reason] = blocked.get(reason, 0) + 1

        for row in sig.itertuples(index=False):
            i, s = int(row.t_idx), int(row.side)
            t = self.times[i]
            if s == -1 and not cfg.allow_shorts:
                block("shorts_off"); continue
            if i < pos_exit_idx or (i == pos_exit_idx
                                    and not pos_exit_stale):
                block("in_position"); continue
            if cooldown_until[s] is not None and t < cooldown_until[s]:
                block("cooldown"); continue
            if breaker_until is not None and t < breaker_until:
                block("circuit_breaker"); continue
            if rt.get(self.month[i], 0) >= cfg.rt_hard_cap_month:
                block("rt_cap"); continue
            if self.gap[i] or np.isnan(self.op[i]):
                block("gap"); continue
            sigma, trail_dist = float(row.sigma), float(row.trail_dist)
            if np.isnan(sigma):
                block("no_sigma"); continue
            if np.isnan(trail_dist):
                block("no_atr"); continue
            r_frac = (float(row.r_frac_override)
                      if not np.isnan(row.r_frac_override)
                      else max(sigma, cfg.r_floor))
            risk_dollars = float(row.risk_per_r) * cash
            entry = float(self.op[i])
            size_frac = float(row.size_frac)
            qty = s * size_frac * risk_dollars / (r_frac * entry)
            tranche_notional = size_frac * risk_dollars / r_frac
            fills = [(qty, entry, cfg.fee * abs(qty) * entry)]
            cash += -qty * entry - fills[0][2]
            rt[self.month[i]] = rt.get(self.month[i], 0) + 1
            stop = entry * (1 - s * r_frac)
            stop_kind = "stop"
            extreme, tranches = entry, 1
            be_done = trail_active = False
            pending_stop = None
            pending_exit = None
            last_close = np.nan
            exit_idx, exit_price, exit_reason = None, None, None
            j = i
            while j < len(self.times):
                op, hi, lo, cl = (self.op[j], self.hi[j],
                                  self.lo[j], self.cl[j])
                is_gap = bool(self.gap[j]) or np.isnan(op)
                if pending_stop is not None:
                    price, kind = pending_stop
                    if (price > stop) if s == 1 else (price < stop):
                        stop, stop_kind = price, kind
                    pending_stop = None
                if pending_exit and not is_gap:
                    exit_idx, exit_price = j, float(op)
                    exit_reason = pending_exit
                    break
                if (j > i and self.hour[j] in (0, 6, 12, 18)
                        and not is_gap and not np.isnan(last_close)
                        and cfg.pyramid_levels_r):
                    mark_r = s * (last_close / entry - 1) / r_frac
                    want = None
                    if tranches == 1 and mark_r >= cfg.pyramid_levels_r[0]:
                        want = cfg.pyramid_levels_r[0]
                    elif (tranches == 2 and len(cfg.pyramid_levels_r) > 1
                          and mark_r >= cfg.pyramid_levels_r[1]):
                        want = cfg.pyramid_levels_r[1]
                    if want is not None:
                        eq = cash + qty * last_close
                        room = (cfg.max_exposure * eq
                                - abs(qty) * float(op)) / (
                                    1 + cfg.max_exposure * cfg.fee)
                        add_notional = min(tranche_notional, room)
                        if add_notional > 0:
                            add_qty = s * add_notional / float(op)
                            fee = cfg.fee * abs(add_qty) * float(op)
                            cash += -add_qty * float(op) - fee
                            fills.append((add_qty, float(op), fee))
                            qty += add_qty
                            tranches += 1
                if not is_gap:
                    stop_hit = lo <= stop if s == 1 else hi >= stop
                    if stop_hit:
                        fill = op if (s == 1 and op < stop) or \
                            (s == -1 and op > stop) else stop
                        exit_idx, exit_price = j, float(fill)
                        exit_reason = {"stop": "stop", "be": "stop_be",
                                       "trail": "stop_trail"}[stop_kind]
                        break
                    extreme = max(extreme, hi) if s == 1 \
                        else min(extreme, lo)
                    fav = s * ((hi if s == 1 else lo) / entry - 1) / r_frac
                    cand = []
                    if fav >= 1.0 and not be_done:
                        be_done = True
                        cand.append((entry * (1 + s * cfg.be_offset), "be"))
                    if fav >= 2.0:
                        trail_active = True
                    if trail_active:
                        cand.append((extreme - s * trail_dist, "trail"))
                    if cand:
                        pending_stop = max(cand, key=lambda x: s * x[0])
                    held_h = (j - i) + 1.0  # hourly bars
                    mark_r = s * (float(cl) / entry - 1) / r_frac
                    if held_h >= float(row.stale_hours) \
                            and mark_r < cfg.stale_r:
                        pending_exit = "stale"
                    last_close = float(cl)
                j += 1
            if exit_idx is None:
                if cfg.force_close_end and not np.isnan(last_close):
                    exit_idx = len(self.times) - 1
                    exit_price, exit_reason = float(last_close), "end"
                else:
                    # open at end: cash already spent; record nothing,
                    # block everything after (position still open)
                    pos_exit_idx, pos_exit_stale = len(self.times), False
                    continue
            fee = cfg.fee * abs(qty) * exit_price
            cash += qty * exit_price - fee
            fills.append((-qty, exit_price, fee))
            gross = -sum(q * p for q, p, _ in fills)
            fees = sum(f for _, _, f in fills)
            net = gross - fees
            trades.append({
                "decision_time": t, "entry_time": t,
                "exit_time": self.times[exit_idx], "side": s,
                "entry_price": entry, "exit_price": exit_price,
                "qty": abs(qty), "tranches": tranches,
                "r_frac": r_frac, "risk_dollars": risk_dollars,
                "gross_pnl": gross, "fees": fees, "net_pnl": net,
                "r_multiple": net / risk_dollars,
                "exit_reason": exit_reason,
                "hold_hours": float(exit_idx - i),
                "sig_idx": int(row.sig_idx)})
            pos_exit_idx = exit_idx
            pos_exit_stale = exit_reason == "stale"
            if exit_reason.startswith("stop") and gross < 0:
                cooldown_until[s] = self.times[exit_idx] + pd.Timedelta(
                    hours=cfg.cooldown_hours)
                stopouts.append(self.times[exit_idx])
                recent = [x for x in stopouts
                          if self.times[exit_idx] - x
                          <= pd.Timedelta(hours=cfg.breaker_window_h)]
                if len(recent) >= cfg.breaker_n:
                    breaker_until = self.times[exit_idx] + pd.Timedelta(
                        hours=cfg.breaker_pause_h)
        return pd.DataFrame(trades), blocked


# ------------------------------------------------------------- data prep
def load_all():
    manifest = json.loads((ROOT / "data/book6/manifest.json").read_text())
    lock = pd.Timestamp(manifest["lockbox_start"])
    bars_all = bd.load_bars()
    warm, _ = bd.lockbox_split(bars_all[bars_all.index >= WARMUP_START],
                               lock)
    dev_bars, _ = bd.lockbox_split(
        bars_all[bars_all.index >= DESIGN_START], lock)
    del bars_all
    assert warm.index.max() < lock and dev_bars.index.max() < lock
    feats_all = bf.build_features(warm, dvol=bd.load_dvol())
    feats = feats_all[(feats_all.index >= DESIGN_START)
                      & (feats_all.index < lock)]
    assert feats.index.max() < lock
    aux = bt.aux_from_features(feats)
    atr24_h = bf.atr_wilder(warm, 24)
    atr24_dec = atr24_h.reindex(
        feats.index - pd.Timedelta(hours=1)).to_numpy(float)
    base_X = feats[list(FEATURES_CORE) + list(FEATURES_GATED)] \
        .to_numpy(float)
    base_X = np.column_stack(
        [base_X, np.isnan(feats["dvol_z"].to_numpy(float)).astype(float)])
    # candidate pools + labels from batch-2 cache (same definitions)
    label_out = pickle.loads(
        (OUT_DIR / "batch2-cache" / "labels.pkl").read_bytes())
    pools = {}
    for name, params in (("base", rule.RuleParams()),
                         ("loose", replace(rule.RuleParams(),
                                           er72_min=0.24))):
        signals = rule.trend_signals(feats, params)
        cand_pos = np.where(signals["side"].to_numpy() != 0)[0]
        rows = []
        for pos in cand_pos:
            lab = label_out[(name, int(pos))]
            rows.append({"pos": int(pos), "time": feats.index[pos],
                         "side": int(signals["side"].iloc[pos]),
                         "y": lab["y"] if lab else None,
                         "r": lab["r"] if lab else None,
                         "exit_time": pd.Timestamp(lab["exit_time"])
                         if lab else pd.NaT,
                         "truncated": lab["truncated"] if lab else True})
        pools[name] = {"params": params, "signals": signals,
                       "cand": pd.DataFrame(rows),
                       "X": base_X[cand_pos]}
    assert int((pools["base"]["cand"]["side"] == 1).sum()) == 460
    assert int((pools["base"]["cand"]["side"] == -1).sum()) == 298
    G.update(lock=lock, warm=warm, dev_bars=dev_bars, feats=feats,
             feats_all=feats_all, aux=aux, atr24_dec=atr24_dec,
             pools=pools, cfg=Book6Config(),
             aux_sigma_arr=aux["sigma24_har"].to_numpy(float),
             aux_atr_arr=aux["atr"].to_numpy(float),
             bar_pos={t: i for i, t in enumerate(dev_bars.index)},
             dec_pos={t: i for i, t in enumerate(feats.index)})
    return G


def sig_frame(times, sides, sigmas, trail_dists, stale_hours=96.0,
              size_frac=1.0, risk_per_r=0.005, r_frac_override=None,
              sig_idx=None):
    n = len(times)
    def arr(v, default):
        if np.isscalar(v):
            return np.full(n, float(v))
        return np.asarray(v, float)
    return pd.DataFrame({
        "t_idx": [G["bar_pos"][pd.Timestamp(t)] for t in times],
        "side": np.asarray(sides, int),
        "sigma": arr(sigmas, np.nan),
        "trail_dist": arr(trail_dists, np.nan),
        "stale_hours": arr(stale_hours, 96.0),
        "size_frac": arr(size_frac, 1.0),
        "risk_per_r": arr(risk_per_r, 0.005),
        "r_frac_override": (np.full(n, np.nan) if r_frac_override is None
                            else arr(r_frac_override, np.nan)),
        "sig_idx": (np.arange(n) if sig_idx is None
                    else np.asarray(sig_idx, int))})


def cand_signals(pool_name, cand_idx, trail_mult=2.0, atr_basis="atr14",
                 stale_hours=96.0, size_frac=1.0, risk_per_r=0.005,
                 trail_dists=None, stale_arr=None):
    """Signals for candidate rows (long or short as in pool)."""
    cand = G["pools"][pool_name]["cand"]
    sub = cand.iloc[list(cand_idx)]
    times = sub["time"].tolist()
    sigmas = G["aux"]["sigma24_har"].loc[times].to_numpy(float)
    if trail_dists is None:
        if atr_basis == "atr14":
            atr = G["aux"]["atr"].loc[times].to_numpy(float)
        else:
            atr = G["atr24_dec"][sub["pos"].to_numpy(int)]
        trail_dists = trail_mult * atr
    return sig_frame(times, sub["side"].to_numpy(int), sigmas,
                     trail_dists,
                     stale_hours=stale_arr if stale_arr is not None
                     else stale_hours,
                     size_frac=size_frac, risk_per_r=risk_per_r,
                     sig_idx=np.asarray(list(cand_idx), int))


def cpcv_setup():
    n = len(G["feats"])
    splits = cpcv.cpcv_splits(n)
    groups = cpcv.make_groups(n, 12)
    intervals = [(G["feats"].index[g[0]], G["feats"].index[g[-1]])
                 for g in groups]
    paths = cpcv.cpcv_paths()
    G.update(splits=splits, groups=groups, group_intervals=intervals,
             paths=paths, path0_ids=paths[0])
    return splits, paths


def split_cand_tt(pool_name):
    cand = G["pools"][pool_name]["cand"]
    out = []
    for s in G["splits"]:
        intervals = [G["group_intervals"][g] for g in s.test_groups]
        out.append((_train_candidates(cand, s.train_idx, intervals),
                    _test_candidates(cand, s.test_idx)))
    return out


def evaluate_cpcv(signal_builder, cfg=None):
    """signal_builder(split_i, test_cand_idx_base) -> sig DataFrame.
    Returns (pooled paths dict, path0 trades, split trades)."""
    cfg = cfg or replace(G["cfg"], allow_shorts=False)
    sim = Sim(G["dev_bars"], cfg)
    split_trades = []
    tt = split_cand_tt("base")
    for si, (tr, te) in enumerate(tt):
        sig = signal_builder(si, te)
        trades, _ = sim.run(sig) if len(sig) else (pd.DataFrame(), {})
        split_trades.append(trades)
    pooled = pool_paths([[split_trades[i] for i in p]
                         for p in G["paths"]])
    frames = [split_trades[i] for i in G["path0_ids"] if len(split_trades[i])]
    path0 = pd.concat(frames, ignore_index=True) if frames \
        else pd.DataFrame(columns=["r_multiple", "decision_time"])
    return pooled, path0, split_trades


def base_long_builder(si, te):
    cand = G["pools"]["base"]["cand"]
    idx = [ci for ci in te if int(cand["side"].iloc[ci]) == 1]
    return cand_signals("base", idx)


# ------------------------------------------------------------- validation
def validate_sim(base_path0, base_full):
    """Exact-match fast sim vs real backtester; sanity vs batch 2."""
    out = {}
    # sanity gate first (batch2-longs.md headline)
    s = slice_stats(base_path0)
    out["base_path0"] = {"n": s["full"]["n"], "total_r": s["full"]["total_r"],
                         "exp_r": s["full"]["exp_r"],
                         "n2021": s["from2021"]["n"],
                         "exp2021": s["from2021"]["exp_r"],
                         "total2021": s["from2021"]["total_r"]}
    assert s["full"]["n"] == 155, out["base_path0"]
    assert abs(s["full"]["total_r"] - 45.66) < 0.01, out["base_path0"]
    assert s["from2021"]["n"] == 95
    assert abs(s["from2021"]["exp_r"] - 0.148) < 0.001
    # real backtester, full-dev base longs
    cand = G["pools"]["base"]["cand"]
    long_idx = np.where(cand["side"].to_numpy() == 1)[0]
    times = cand["time"].iloc[long_idx]
    dec = pd.DataFrame({"side": 1}, index=pd.DatetimeIndex(times))
    real = bt.run_backtest(G["dev_bars"], dec,
                           replace(G["cfg"], allow_shorts=False),
                           aux=G["aux"].loc[times])
    out["full_dev_real_vs_sim"] = {
        "n_real": int(len(real.trades)), "n_sim": int(len(base_full)),
        "total_r_real": float(real.trades["r_multiple"].sum()),
        "total_r_sim": float(base_full["r_multiple"].sum()),
        "max_abs_r_diff": float(np.max(np.abs(
            real.trades["r_multiple"].to_numpy()
            - base_full["r_multiple"].to_numpy())))}
    assert out["full_dev_real_vs_sim"]["max_abs_r_diff"] < 1e-9
    # uniform trail/stale overrides vs real cfg
    for name, cfg_r, kw in (
            ("trail3", replace(G["cfg"], allow_shorts=False,
                               trail_atr_mult=3.0), {"trail_mult": 3.0}),
            ("stale48", replace(G["cfg"], allow_shorts=False,
                                stale_hours=48.0), {"stale_hours": 48.0})):
        real2 = bt.run_backtest(G["dev_bars"], dec, cfg_r,
                                aux=G["aux"].loc[times])
        sim2, _ = Sim(G["dev_bars"],
                      replace(G["cfg"], allow_shorts=False)).run(
                          cand_signals("base", long_idx, **kw))
        d = float(np.max(np.abs(real2.trades["r_multiple"].to_numpy()
                                - sim2["r_multiple"].to_numpy()))) \
            if len(real2.trades) == len(sim2) else None
        out[name] = {"n_real": int(len(real2.trades)),
                     "n_sim": int(len(sim2)), "max_abs_r_diff": d}
        assert d is not None and d < 1e-9, out[name]
    return out


# ------------------------------------------------------------- duration
def duration_dataset():
    """Trend-card duration rows (dev decision grid positions)."""
    feats_all, warm = G["feats_all"], G["warm"]
    idx = feats_all.index
    d24 = feats_all["ema24_dist_atr"].to_numpy(float)
    d72 = feats_all["ema72_dist_atr"].to_numpy(float)
    er = feats_all["er72"].to_numpy(float)
    side = np.where((d24 > 0) & (d72 > d24), 1,
                    np.where((d24 < 0) & (d72 < d24), -1, 0))
    n_all = len(idx)
    age_ep = np.full(n_all, np.nan)
    i = 0
    while i < n_all:
        if side[i] == 0:
            i += 1
            continue
        j = i
        while j + 1 < n_all and side[j + 1] == side[i]:
            j += 1
        age_ep[i:j + 1] = np.arange(j - i + 1)
        i = j + 1
    ext = side * d72
    er_slope = np.full(n_all, np.nan)
    er_slope[4:] = er[4:] - er[:-4]
    hi72 = warm["high"].rolling(72, min_periods=72).max()
    lo72 = warm["low"].rolling(72, min_periods=72).min()
    bo_l = (warm["close"] > hi72.shift(1)).astype(float) \
        .reindex(idx - pd.Timedelta(hours=1)).to_numpy(float)
    bo_s = (warm["close"] < lo72.shift(1)).astype(float) \
        .reindex(idx - pd.Timedelta(hours=1)).to_numpy(float)
    hi_s = hi72.reindex(idx - pd.Timedelta(hours=1)).to_numpy(float)
    lo_s = lo72.reindex(idx - pd.Timedelta(hours=1)).to_numpy(float)
    close = feats_all["aux_close"].to_numpy(float)
    atr = feats_all["aux_atr"].to_numpy(float)
    pullback = np.where(side == 1, (hi_s - close) / atr,
                        np.where(side == -1, (close - lo_s) / atr, np.nan))
    bo_age = np.full(n_all, np.inf)
    last = {1: -10 ** 9, -1: -10 ** 9}
    for i in range(n_all):
        if bo_l[i] == 1:
            last[1] = i
        if bo_s[i] == 1:
            last[-1] = i
        if side[i] != 0 and last[side[i]] > -10 ** 8:
            bo_age[i] = i - last[side[i]]
    # lifetime L (40-bar censor), future within feats_all (< lockbox)
    L = np.full(n_all, np.nan)
    remaining = (side != 0) & (np.arange(n_all) + 40 < n_all)
    for k in range(1, 41):
        future = np.full(n_all, np.nan)
        future[:n_all - k] = d72[k:]
        hit = remaining & np.isnan(L) & (side * future <= 0)
        L[hit] = k
    L[remaining & np.isnan(L)] = 40
    dev_mask = (idx >= DESIGN_START) & (idx < G["lock"])
    pos_dev = np.where(dev_mask)[0]
    X = np.column_stack([
        age_ep, np.minimum(bo_age, 40), ext, er, er_slope, pullback,
        side * feats_all["ha6_run"].to_numpy(float),
        feats_all["rv_ratio"].to_numpy(float), side.astype(float)])
    rows = np.where(dev_mask & (side != 0) & remaining)[0]
    G["dur"] = {"X_all_dev": X[pos_dev], "rows_dec_pos": rows - pos_dev[0],
                "X": X[rows], "y": L[rows], "side": side[pos_dev],
                "times": idx[pos_dev]}
    return G["dur"]


def _dur_fit_predict(train_dec_pos_mask, predict_dec_positions):
    from sklearn.ensemble import HistGradientBoostingRegressor
    dur = G["dur"]
    tr = np.where(train_dec_pos_mask[dur["rows_dec_pos"]])[0]
    m = HistGradientBoostingRegressor(
        loss="quantile", quantile=0.50, max_iter=40, max_bins=32,
        learning_rate=0.10, max_leaf_nodes=15, min_samples_leaf=40,
        l2_regularization=1.0, early_stopping=False, random_state=0)
    m.fit(dur["X"][tr], dur["y"][tr])
    pred = np.clip(m.predict(dur["X_all_dev"][predict_dec_positions]),
                   1, 40)
    return pred, len(tr)


def _dur_split_task(si):
    """T2/T3: q50 for test base-long candidates + tercile cutoffs
    from train base-long candidate preds (purge40/embargo28 around
    the split's test groups for duration training)."""
    n = len(G["feats"])
    banned = np.zeros(n, bool)
    for g in G["splits"][si].test_groups:
        lo, hi = G["groups"][g][0], G["groups"][g][-1] + 1
        banned[max(0, lo - 40):lo] = True
        banned[hi:min(n, hi + 28)] = True
        banned[G["groups"][g]] = True
    cand = G["pools"]["base"]["cand"]
    tt = split_cand_tt("base")[si]
    test_long = [ci for ci in tt[1] if int(cand["side"].iloc[ci]) == 1]
    train_long = [ci for ci in tt[0] if int(cand["side"].iloc[ci]) == 1]
    pred_test, ntr = _dur_fit_predict(
        ~banned, cand["pos"].to_numpy(int)[test_long])
    pred_train, _ = _dur_fit_predict(
        ~banned, cand["pos"].to_numpy(int)[train_long]) \
        if False else (None, None)
    # refit avoided: second call above disabled; do single-fit path:
    return si, test_long, pred_test, train_long, ntr, banned


def duration_split_preds(pool):
    """Parallel q50 preds per CPCV split; cutoffs from train preds
    computed with the same fitted model inside worker variant."""
    cache = CACHE / "duration_split_preds.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    out = {}
    for si, test_long, pred_test, train_long, ntr, banned in \
            pool.map(_dur_split_task_full, range(66)):
        out[si] = {"test_long": test_long, "pred_test": pred_test,
                   "cutoffs": train_long, "n_train_rows": ntr}
    cache.write_bytes(pickle.dumps(out))
    return out


def _dur_split_task_full(si):
    from sklearn.ensemble import HistGradientBoostingRegressor
    n = len(G["feats"])
    banned = np.zeros(n, bool)
    for g in G["splits"][si].test_groups:
        lo, hi = G["groups"][g][0], G["groups"][g][-1] + 1
        banned[max(0, lo - 40):lo] = True
        banned[hi:min(n, hi + 28)] = True
        banned[G["groups"][g]] = True
    dur = G["dur"]
    tr = np.where((~banned)[dur["rows_dec_pos"]])[0]
    m = HistGradientBoostingRegressor(
        loss="quantile", quantile=0.50, max_iter=40, max_bins=32,
        learning_rate=0.10, max_leaf_nodes=15, min_samples_leaf=40,
        l2_regularization=1.0, early_stopping=False, random_state=0)
    m.fit(dur["X"][tr], dur["y"][tr])
    cand = G["pools"]["base"]["cand"]
    tt = split_cand_tt("base")[si]
    test_long = [ci for ci in tt[1] if int(cand["side"].iloc[ci]) == 1]
    train_long = [ci for ci in tt[0] if int(cand["side"].iloc[ci]) == 1]
    pred_test = np.clip(m.predict(
        dur["X_all_dev"][cand["pos"].to_numpy(int)[test_long]]), 1, 40)
    pred_train = np.clip(m.predict(
        dur["X_all_dev"][cand["pos"].to_numpy(int)[train_long]]), 1, 40)
    cutoffs = np.quantile(pred_train, [1 / 3, 2 / 3]).tolist()
    return si, test_long, pred_test, cutoffs, len(tr), None


# ------------------------------------------------------------- washout
def washout_prep():
    warm, dev = G["warm"], G["dev_bars"]
    close, high, low, vol = (warm[c] for c in
                             ("close", "high", "low", "volume"))
    atr24 = bf.atr_wilder(warm, 24)
    depth = (high.rolling(168, min_periods=168).max() - close) / atr24
    thr = depth.rolling(24 * 365 * 3, min_periods=24 * 365) \
        .quantile(0.90)
    eligible = (depth >= thr).fillna(False)
    ll = low.rolling(14, min_periods=14).min()
    hh = high.rolling(14, min_periods=14).max()
    k = 100 * (close - ll) / (hh - ll).replace(0, np.nan)
    d = k.rolling(3, min_periods=3).mean()
    cross = (k < 20) & (k > d) & (k.shift(1) <= d.shift(1))
    vz = (vol - vol.rolling(168, min_periods=168).mean()) / \
        vol.rolling(168, min_periods=168).std()
    ha = bf.heikin_ashi(warm)
    ha_green = ha["ha_close"] > ha["ha_open"]
    flip = ha_green & ~ha_green.shift(1, fill_value=False)
    flip_recent = flip | flip.shift(1, fill_value=False) | \
        flip.shift(2, fill_value=False)
    signature = (eligible & cross & (vz > 0.8) & flip_recent).fillna(False)
    dev_idx = dev.index
    out = {"depth": depth.reindex(dev_idx), "thr": thr.reindex(dev_idx),
           "eligible": eligible.reindex(dev_idx).fillna(False),
           "signature": signature.reindex(dev_idx).fillna(False),
           "k": k.reindex(dev_idx), "d": d.reindex(dev_idx),
           "vol_z": vz.reindex(dev_idx), "atr24": atr24.reindex(dev_idx)}
    G["wash"] = out
    return out


def washout_signals(sig_times, stale_hours=96.0):
    """Entry next 1h open after signature bar close; aux from last
    decision row <= entry time."""
    feats, aux = G["feats"], G["aux"]
    rows_t, sigmas, trails = [], [], []
    for t in sig_times:
        entry_t = pd.Timestamp(t) + pd.Timedelta(hours=1)
        if entry_t >= G["lock"] or entry_t not in G["bar_pos"]:
            continue
        if entry_t.date() == pd.Timestamp("2026-12-18").date():
            continue  # frozen exclusion (outside dev; see docstring)
        di = int(np.searchsorted(feats.index.values,
                                 np.datetime64(entry_t), side="right")) - 1
        rows_t.append(entry_t)
        sigmas.append(float(G["aux_sigma_arr"][di]))
        trails.append(2.0 * float(G["aux_atr_arr"][di]))
    return sig_frame(rows_t, [1] * len(rows_t), sigmas, trails,
                     stale_hours=stale_hours, risk_per_r=0.0025)


# ------------------------------------------------------------- shorts prep
def shorts_prep():
    feats, warm = G["feats"], G["warm"]
    hurdle = (G["atr24_dec"] / feats["aux_close"].to_numpy(float)) / 0.0030
    daily = warm.resample("1D").agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"),
        close=("close", "last"), volume=("volume", "sum"))
    sma = daily["close"].rolling(200).mean()
    gate_d = (daily["close"] < sma) & (sma < sma.shift(30))
    gate_dev = gate_d[(gate_d.index >= DESIGN_START)
                      & (gate_d.index < G["lock"])]
    # merged episodes gap<=30d (batch-2 definition)
    idx, on = gate_dev.index, gate_dev.fillna(False).to_numpy()
    starts = np.where(on & ~np.r_[False, on[:-1]])[0]
    ends = np.where(on & ~np.r_[on[1:], False])[0]
    merged = []
    for a, b in zip(starts, ends):
        if merged and (idx[a] - merged[-1][1]).days - 1 <= 30:
            merged[-1] = (merged[-1][0], idx[b])
        else:
            merged.append((idx[a], idx[b]))
    gate_dec = gate_d.reindex(
        feats.index.floor("D") - pd.Timedelta(days=1)) \
        .fillna(False).to_numpy(bool)
    sig = G["pools"]["base"]["signals"]["side"].to_numpy()
    G["shorts"] = {"hurdle": hurdle, "gate_dec": gate_dec,
                   "gate_dev": gate_dev, "merged_episodes": merged,
                   "daily": daily, "mirrored_short": sig == -1}
    return G["shorts"]


def short_signals(mask):
    feats = G["feats"]
    times = feats.index[np.where(mask)[0]]
    return sig_frame(times, [-1] * len(times),
                     G["aux"]["sigma24_har"].loc[times].to_numpy(float),
                     2.0 * G["aux"]["atr"].loc[times].to_numpy(float),
                     size_frac=0.5)


SHORT_CFG = lambda: replace(Book6Config(), allow_shorts=True,
                            short_size_frac=0.5, max_exposure=0.375,
                            pyramid_levels_r=(1.0,),
                            force_close_end=True)


# ------------------------------------------------------------- placebos
def _placebo_long_task(seed):
    """P0: quarter-matched random 6h long entries."""
    rng = np.random.default_rng(91000 + seed)
    times = []
    for q, (pool_times, k) in G["p0_quarters"].items():
        pick = rng.choice(len(pool_times), size=min(k, len(pool_times)),
                          replace=False)
        times.extend(pool_times[np.sort(pick)])
    times = pd.DatetimeIndex(sorted(times))
    pos = np.array([G["dec_pos"][t] for t in times])
    sig = sig_frame(times, [1] * len(times), G["aux_sigma_arr"][pos],
                    2.0 * G["aux_atr_arr"][pos])
    trades, _ = Sim(G["dev_bars"],
                    replace(G["cfg"], allow_shorts=False)).run(sig)
    return _placebo_summary(trades)


def _placebo_summary(trades):
    if len(trades) == 0:
        return {"n": 0, "total_r": 0.0, "exp_r": None, "n2021": 0,
                "total2021_r": 0.0, "exp2021_r": None}
    r = trades["r_multiple"].to_numpy(float)
    m = (pd.to_datetime(trades["decision_time"]) >= "2021-01-01").to_numpy()
    return {"n": int(len(r)), "total_r": float(r.sum()),
            "exp_r": float(r.mean()), "n2021": int(m.sum()),
            "total2021_r": float(r[m].sum()) if m.sum() else 0.0,
            "exp2021_r": float(r[m].mean()) if m.sum() else None}


def _placebo_wash_task(task):
    seed, mode = task
    rng = np.random.default_rng(92000 + seed)
    elig_times = G["wash_elig_times"]
    if mode == "eligible":
        pick = rng.choice(len(elig_times),
                          size=min(G["wash_k"], len(elig_times)),
                          replace=False)
        times = elig_times[np.sort(pick)]
    else:  # quarter-matched eligible
        times = []
        for q, (pool_times, k) in G["wash_quarters"].items():
            pick = rng.choice(len(pool_times),
                              size=min(k, len(pool_times)), replace=False)
            times.extend(pool_times[np.sort(pick)])
        times = pd.DatetimeIndex(sorted(times))
    sig = washout_signals(times)
    cfg = replace(G["cfg"], allow_shorts=False, cooldown_hours=24.0,
                  force_close_end=True)
    trades, _ = Sim(G["dev_bars"], cfg).run(sig)
    return _placebo_summary(trades)


def _placebo_short_task(seed):
    rng = np.random.default_rng(93000 + seed)
    pool_idx, k = G["short_placebo_pool"], G["short_placebo_k"]
    pick = rng.choice(pool_idx, size=min(k, len(pool_idx)), replace=False)
    times = G["feats"].index[np.sort(pick)]
    pos = np.array([G["dec_pos"][t] for t in times])
    sig = sig_frame(times, [-1] * len(times), G["aux_sigma_arr"][pos],
                    2.0 * G["aux_atr_arr"][pos], size_frac=0.5)
    trades, _ = Sim(G["dev_bars"], SHORT_CFG()).run(sig)
    return _placebo_summary(trades)


def placebo_p(draws, obs_total, key="total_r"):
    vals = np.array([d[key] for d in draws], float)
    return float((1 + (vals >= obs_total).sum()) / (len(vals) + 1))


# ------------------------------------------------------------- pre-gates
def pregate_p0(pool, base_full):
    feats = G["feats"]
    quarters = {}
    entry_q = pd.PeriodIndex(pd.to_datetime(base_full["decision_time"]),
                             freq="Q")
    dec_q = pd.PeriodIndex(feats.index, freq="Q")
    for q in sorted(set(entry_q)):
        quarters[str(q)] = (feats.index[dec_q == q],
                            int((entry_q == q).sum()))
    G["p0_quarters"] = quarters
    draws = pool.map(_placebo_long_task, range(1000))
    obs = _placebo_summary(base_full)
    plac_exp = np.array([d["exp_r"] for d in draws], float)
    plac_exp21 = np.array([d["exp2021_r"] for d in draws], float)
    # exposure-matched B&H (see docstring)
    eq = base_full["risk_dollars"] / 0.005
    expo = base_full["qty"] * base_full["entry_price"] / eq
    bh_ret = float((expo * (base_full["exit_price"]
                            / base_full["entry_price"] - 1)).sum())
    dev_close = G["dev_bars"]["close"]
    out = {
        "base_full_dev": obs,
        "quarter_entry_counts": {q: k for q, (_, k) in quarters.items()},
        "placebo_draws": 1000,
        "placebo_n_mean": float(np.mean([d["n"] for d in draws])),
        "placebo_total_r_mean": float(np.mean([d["total_r"]
                                               for d in draws])),
        "placebo_total_r_median": float(np.median([d["total_r"]
                                                   for d in draws])),
        "placebo_exp_r_mean": float(plac_exp.mean()),
        "placebo_exp2021_r_mean": float(np.nanmean(plac_exp21)),
        "placebo_adj_exp_r": float(obs["exp_r"] - plac_exp.mean()),
        "placebo_adj_exp2021_r": float(obs["exp2021_r"]
                                       - np.nanmean(plac_exp21)),
        "p_total_r": placebo_p(draws, obs["total_r"]),
        "p_total2021_r": placebo_p(draws, obs["total2021_r"],
                                   "total2021_r"),
        "exposure_matched_bh": {
            "mean_initial_exposure_frac": float(expo.mean()),
            "hold_hours_total": float(base_full["hold_hours"].sum()),
            "bh_total_return_frac_exposure_weighted": bh_ret,
            "bh_r_equivalent_at_0.5pct": bh_ret / 0.005,
            "plain_bh_dev_return_frac": float(
                dev_close.iloc[-1] / dev_close.iloc[0] - 1)},
    }
    adj21 = out["placebo_adj_exp2021_r"]
    out["decision"] = ("proceed" if adj21 >= 0.07 else
                       "proceed_tell_kass_mostly_drift" if adj21 > 0
                       else "freeze_T1_T3")
    return out


def pregate_p1():
    feats = G["feats"]
    close = feats["aux_close"]
    fwd24 = close.shift(-24) / close - 1
    d24 = feats["ema24_dist_atr"].to_numpy(float)
    d72 = feats["ema72_dist_atr"].to_numpy(float)
    trend_long = (d24 > 0) & (d72 > d24)
    rv = feats["rv168_pct"].to_numpy(float)
    cuts = np.nanquantile(rv, [1 / 3, 2 / 3])
    terc = np.digitize(rv, cuts)
    df = pd.DataFrame({"year": feats.index.year, "fwd24": fwd24.to_numpy(),
                       "trend": trend_long, "terc": terc,
                       "atr_pct": (feats["aux_atr"] / close).to_numpy(),
                       "fee_r": (0.0030 / feats["aux_r_frac"]).to_numpy()})
    by_year, by_yt = {}, {}
    for y, g in df.groupby("year"):
        t, u = g[g.trend], g
        by_year[str(int(y))] = {
            "trend_on_n": int(len(t)),
            "trend_fwd24_drift_pct": float(t.fwd24.mean() * 100),
            "uncond_fwd24_drift_pct": float(u.fwd24.mean() * 100),
            "trend_minus_uncond_pp": float(
                (t.fwd24.mean() - u.fwd24.mean()) * 100),
            "atr_pct_median": float(g.atr_pct.median() * 100),
            "fee_in_r_median": float(g.fee_r.median())}
        for tc in range(3):
            gt = t[t.terc == tc]
            by_yt[f"{int(y)}_vol{tc}"] = {
                "n": int(len(gt)),
                "drift_pct": float(gt.fwd24.mean() * 100) if len(gt)
                else None,
                "atr_pct_median": float(gt.atr_pct.median() * 100)
                if len(gt) else None}
    era = {}
    for name, m in (("2018-2020", df.year <= 2020),
                    ("2021+", df.year >= 2021)):
        g, t = df[m], df[m & df.trend]
        era[name] = {"trend_drift_pct": float(t.fwd24.mean() * 100),
                     "uncond_drift_pct": float(g.fwd24.mean() * 100),
                     "trend_minus_uncond_pp": float(
                         (t.fwd24.mean() - g.fwd24.mean()) * 100),
                     "atr_pct_median": float(g.atr_pct.median() * 100),
                     "fee_in_r_median": float(g.fee_r.median())}
    return {"vol_tercile_cuts_rv168_pct": cuts.tolist(),
            "by_year": by_year, "by_year_vol_tercile_trend_on": by_yt,
            "by_era": era}


def _jt_stat(groups):
    stat = 0.0
    for a in range(len(groups)):
        for b in range(a + 1, len(groups)):
            x, y = groups[a], groups[b]
            stat += float((y[None, :] > x[:, None]).sum()
                          + 0.5 * (y[None, :] == x[:, None]).sum())
    return stat


def pregate_p2():
    """Path-0 duration preds (purge40 splits) vs candidate label R."""
    n = len(G["feats"])
    splits40 = cpcv.cpcv_splits(n, purge=40, embargo=28)
    cand = G["pools"]["base"]["cand"]
    pred_by_pos = {}
    for si in G["path0_ids"]:
        test_pos = splits40[si].test_idx
        pred, _ = _dur_fit_predict(
            np.isin(np.arange(n), splits40[si].train_idx), test_pos)
        for p, v in zip(test_pos, pred):
            pred_by_pos[int(p)] = float(v)
    rows = []
    for ci in range(len(cand)):
        if int(cand["side"].iloc[ci]) != 1 or cand["truncated"].iloc[ci]:
            continue
        pos = int(cand["pos"].iloc[ci])
        if pos in pred_by_pos:
            rows.append({"time": cand["time"].iloc[ci],
                         "pred_q50": pred_by_pos[pos],
                         "r": float(cand["r"].iloc[ci])})
    df = pd.DataFrame(rows)
    cuts = df["pred_q50"].quantile([1 / 3, 2 / 3]).to_numpy()
    df["terc"] = np.digitize(df["pred_q50"], cuts)
    out = {"n_candidates": int(len(df)), "tercile_cuts_q50": cuts.tolist(),
           "eras": {}}
    directions = {}
    rng = np.random.default_rng(20261219)
    for era, m in (("pre2021", df.time < "2021-01-01"),
                   ("2021+", df.time >= "2021-01-01")):
        g = df[m]
        groups = [g[g.terc == t]["r"].to_numpy(float) for t in range(3)]
        means = [float(x.mean()) if len(x) else None for x in groups]
        mono_inc = all(means[i] <= means[i + 1] for i in range(2))
        mono_dec = all(means[i] >= means[i + 1] for i in range(2))
        directions[era] = ("increasing" if mono_inc else
                           "decreasing" if mono_dec else "non_monotone")
        obs = _jt_stat(groups)
        pooled = g["r"].to_numpy(float)
        sizes = [len(x) for x in groups]
        null = []
        for _ in range(2000):
            perm = rng.permutation(pooled)
            pg, s0 = [], 0
            for sz in sizes:
                pg.append(perm[s0:s0 + sz]); s0 += sz
            null.append(_jt_stat(pg))
        out["eras"][era] = {
            "tercile_n": sizes, "tercile_mean_r": means,
            "tercile_median_pred_q50": [
                float(g[g.terc == t]["pred_q50"].median())
                for t in range(3)],
            "direction": directions[era],
            "jonckheere_stat": obs,
            "jt_perm_p_increasing": float(
                (1 + (np.array(null) >= obs).sum()) / 2001)}
    out["unlock_T2_T3"] = bool(
        directions["pre2021"] == directions["2021+"]
        and directions["pre2021"] != "non_monotone")
    out["direction"] = directions
    return out


def pregate_p3():
    wash = G["wash"]
    close = G["dev_bars"]["close"]
    out = {"eligible_bars": int(wash["eligible"].sum()),
           "signature_bars": int(wash["signature"].sum()),
           "dev_bars": int(len(close))}
    for name, mask in (("signature", wash["signature"]),
                       ("eligible", wash["eligible"])):
        times = close.index[mask.to_numpy(bool)]
        out[name] = {}
        for h in (24, 72, 168):
            fwd = (close.shift(-h) / close - 1).loc[times].dropna()
            out[name][f"fwd{h}h"] = {
                "n": int(len(fwd)),
                "mean_pct": float(fwd.mean() * 100) if len(fwd) else None,
                "median_pct": float(fwd.median() * 100) if len(fwd)
                else None,
                "share_positive": float((fwd > 0).mean()) if len(fwd)
                else None}
    out["signature_times"] = [str(t) for t in
                              close.index[wash["signature"]
                                          .to_numpy(bool)]]
    return out


def pregate_p4():
    sh = G["shorts"]
    mirrored = sh["mirrored_short"]
    gate = mirrored & sh["gate_dec"]
    out = {"mirrored_shorts": int(mirrored.sum()),
           "after_bear_gate": int(gate.sum()),
           "after_hurdle_ge4": int((gate & (sh["hurdle"] >= 4)).sum()),
           "after_hurdle_ge3": int((gate & (sh["hurdle"] >= 3)).sum()),
           "gate_on_frac_decisions": float(sh["gate_dec"].mean()),
           "merged_episodes": [
               {"start": str(a.date()), "end": str(b.date())}
               for a, b in sh["merged_episodes"]]}
    for thr in (4, 3):
        mask = gate & (sh["hurdle"] >= thr)
        trades, blocked = Sim(G["dev_bars"], SHORT_CFG()).run(
            short_signals(mask))
        out[f"s0_hurdle{thr}"] = {
            "candidates": int(mask.sum()), "trades": int(len(trades)),
            "blocked": blocked,
            "total_r_short": float(trades["r_multiple"].sum() / 0.5)
            if len(trades) else 0.0}
    return out


def _ameta_fit_task(si):
    cand = G["pools"]["base"]["cand"]
    X = G["pools"]["base"]["X"]
    tr, te = split_cand_tt("base")[si]
    gate = meta.fit_gate(X[tr], cand["y"].to_numpy(float)[tr],
                         cand["r"].to_numpy(float)[tr],
                         cand["time"].iloc[tr], cand["exit_time"].iloc[tr])
    q = meta.predict_gate(gate, X[te]) if len(te) else np.array([])
    return si, te, q, gate["threshold"], gate["oof_auc"]


def pregate_p5(pool, base_path0):
    cache = CACHE / "ameta_preds.pkl"
    if cache.exists():
        preds = pickle.loads(cache.read_bytes())
    else:
        preds = {si: (te, q, thr, auc) for si, te, q, thr, auc
                 in pool.map(_ameta_fit_task, range(66))}
        cache.write_bytes(pickle.dumps(preds))
    cand = G["pools"]["base"]["cand"]

    def builder(si, te):
        te_, q, thr, _ = preds[si]
        idx = [ci for ci, qq in zip(te_, q)
               if int(cand["side"].iloc[ci]) == 1 and qq > thr]
        return cand_signals("base", idx)
    pooled, path0, _ = evaluate_cpcv(builder)
    boot = year_block_bootstrap(base_path0, path0)
    return {"ameta_longonly_cpcv_median_exp_r":
            pooled["median_expectancy_r"],
            "ameta_paths_positive": pooled["paths_positive"],
            "ameta_path0": slice_stats(path0),
            "base_path0": slice_stats(base_path0),
            "paired_base_minus_ameta_year_boot": boot,
            "ameta_oof_auc_median": float(np.median(
                [v[3] for v in preds.values() if v[3] is not None]))}, path0


# ------------------------------------------------------------- T1
def _tilt_fit_task(si):
    loose, base = G["pools"]["loose"]["cand"], G["pools"]["base"]["cand"]
    split = G["splits"][si]
    intervals = [G["group_intervals"][g] for g in split.test_groups]
    allowed = set(split.train_idx.tolist())
    mask = np.array([p in allowed for p in loose["pos"]]) \
        & (loose["side"].to_numpy() == 1) \
        & ~loose["truncated"].to_numpy(bool)
    mask &= meta.drop_label_overlap(loose["time"], loose["exit_time"],
                                   intervals)
    tr = np.where(mask)[0]
    y = np.clip(loose["r"].to_numpy(float)[tr], -4.0, 4.0)
    w_uniq = meta.uniqueness_weights(loose["time"].iloc[tr],
                                     loose["exit_time"].iloc[tr])
    t_ref = loose["time"].iloc[tr].max()
    age_y = (t_ref - loose["time"].iloc[tr]).dt.total_seconds() \
        / (365.25 * 86400)
    w = w_uniq * np.power(0.5, age_y.to_numpy(float) / 3.0)
    blend = meta._fit_blend_reg(G["pools"]["loose"]["X"][tr], y, w,
                                ("ridge", "et"), meta.SEEDS)
    te = _test_candidates(base, split.test_idx)
    test_long = [ci for ci in te if int(base["side"].iloc[ci]) == 1]
    pred_test = meta._predict_blend_reg(
        blend, G["pools"]["base"]["X"][test_long])
    test_start = G["feats"].index[split.test_idx].min()
    ref_mask = (base["side"].to_numpy() == 1) \
        & (base["time"] >= test_start - pd.Timedelta(days=3 * 365.25)) \
        & (base["time"] < test_start)
    ref_idx = np.where(ref_mask.to_numpy())[0]
    pred_ref = meta._predict_blend_reg(
        blend, G["pools"]["base"]["X"][ref_idx]) if len(ref_idx) \
        else np.array([])
    mult = {}
    for ci, p in zip(test_long, pred_test):
        if len(pred_ref):
            rank = (float((pred_ref < p).sum())
                    + 0.5 * float((pred_ref == p).sum())) / len(pred_ref)
        else:
            rank = 0.5
        mult[int(ci)] = 0.75 + 0.5 * rank
    return si, test_long, pred_test, mult, len(tr), len(ref_idx)


# ------------------------------------------------------------- T5 daily
def daily_prep():
    daily = G["shorts"]["daily"].copy()
    daily["atr14"] = bf.atr_wilder(daily, 14)
    daily["prior100_low_close"] = daily["close"].rolling(100).min().shift(1)
    daily["prior20_high_close"] = daily["close"].rolling(20).max().shift(1)
    G["daily"] = daily
    return daily


def daily_short_sim(signal_day_idx):
    daily = G["daily"]
    op, hi, cl = (daily[c].to_numpy(float) for c in ("open", "high",
                                                    "close"))
    atr = daily["atr14"].to_numpy(float)
    hi20 = daily["prior20_high_close"].to_numpy(float)
    times = daily.index
    cash, trades, blocked = 100_000.0, [], {}
    pos_exit_idx, pos_exit_close = -1, False
    for d in sorted(signal_day_idx):
        e = d + 1
        if e >= len(daily) or times[e] >= G["lock"]:
            blocked["no_entry_bar"] = blocked.get("no_entry_bar", 0) + 1
            continue
        if e < pos_exit_idx or (e == pos_exit_idx and not pos_exit_close):
            blocked["in_position"] = blocked.get("in_position", 0) + 1
            continue
        if np.isnan(atr[d]):
            blocked["no_atr"] = blocked.get("no_atr", 0) + 1
            continue
        entry = float(op[e])
        stop = entry + 3.0 * float(atr[d])
        dist = stop - entry
        risk_dollars = 0.0025 * cash
        qty = -risk_dollars / dist
        fills = [(qty, entry, 0.0015 * abs(qty) * entry)]
        cash += -qty * entry - fills[0][2]
        exit_idx = exit_price = None
        exit_reason = None
        pending = False
        j = e
        while j < len(daily) and times[j] < G["lock"]:
            if pending:
                exit_idx, exit_price, exit_reason = j, float(op[j]), \
                    "close_exit"
                break
            if hi[j] >= stop:
                exit_idx = j
                exit_price = float(op[j]) if op[j] > stop else float(stop)
                exit_reason = "stop"
                break
            if not np.isnan(hi20[j]) and cl[j] > hi20[j]:
                pending = True
            j += 1
        if exit_idx is None:
            exit_idx = int(np.where(times < G["lock"])[0][-1])
            exit_price, exit_reason = float(cl[exit_idx]), "end"
        fee = 0.0015 * abs(qty) * exit_price
        cash += qty * exit_price - fee
        fills.append((-qty, exit_price, fee))
        gross = -sum(q * p for q, p, _ in fills)
        fees = sum(f for _, _, f in fills)
        net = gross - fees
        trades.append({"decision_time": times[e], "entry_time": times[e],
                       "exit_time": times[exit_idx], "side": -1,
                       "entry_price": entry, "exit_price": exit_price,
                       "qty": abs(qty), "tranches": 1,
                       "r_frac": dist / entry,
                       "risk_dollars": risk_dollars, "gross_pnl": gross,
                       "fees": fees, "net_pnl": net,
                       "r_multiple": net / risk_dollars,
                       "exit_reason": exit_reason,
                       "hold_hours": float((exit_idx - e) * 24),
                       "sig_idx": int(d)})
        pos_exit_idx, pos_exit_close = exit_idx, \
            exit_reason == "close_exit"
    return pd.DataFrame(trades), blocked


def _placebo_daily_task(seed):
    rng = np.random.default_rng(94000 + seed)
    pool_idx, k = G["daily_placebo_pool"], G["daily_placebo_k"]
    pick = rng.choice(pool_idx, size=min(k, len(pool_idx)), replace=False)
    trades, _ = daily_short_sim(np.sort(pick).tolist())
    return _placebo_summary(trades)


# ------------------------------------------------------------- trial utils
def paired_d_2021(variant_path0, base_path0):
    def tot21(tr):
        m = pd.to_datetime(tr["decision_time"]) >= "2021-01-01"
        return float(tr.loc[m, "r_multiple"].sum()), int(m.sum())
    vt, _ = tot21(variant_path0)
    bt_, bn = tot21(base_path0)
    return (vt - bt_) / bn if bn else None


def crown_ruling(stats, boot_share, placebo_p_val, paired_applicable=True):
    legs = {
        "p2021_ge_0.60": bool(stats["crown_posterior_2021"]
                              ["p_positive"] is not None
                              and stats["crown_posterior_2021"]
                              ["p_positive"] >= 0.60),
        "n2021_ge_40": bool(stats["from2021"]["n"] >= 40),
        "pfull_ge_0.90": bool(stats["crown_posterior_full"]
                              ["p_positive"] is not None
                              and stats["crown_posterior_full"]
                              ["p_positive"] >= 0.90),
        "paired_boot_ge_0.90": bool(paired_applicable
                                    and boot_share is not None
                                    and boot_share >= 0.90),
        "top_le_35pct": bool(stats["full"]["top_share"] is not None
                             and stats["full"]["top_share"] <= 0.35),
        "ex_top3_gt_0": bool(stats["full"]["ex_top3_total_r"] > 0),
        "placebo_p_lt_0.10": bool(placebo_p_val is not None
                                  and placebo_p_val < 0.10),
        "recorder_30d_95pct": False,
    }
    return {"legs": legs, "crown_eligible": bool(all(legs.values())),
            "seat_change": "none (recorder leg unmet for all; Kass "
                           "ruling required regardless)"}


def trial_record(key, desc, config, trades, base_path0, pooled=None,
                 boot_vs_base=True, extra=None):
    stats = slice_stats(trades)
    boot = year_block_bootstrap(trades, base_path0) \
        if boot_vs_base and len(trades) else None
    rec = {"key": key, "description": desc, "config": config,
           "config_hash": config_hash(config), "stats": stats,
           "cpcv": ({"median_exp_r": pooled["median_expectancy_r"],
                     "paths_positive": pooled["paths_positive"],
                     "path_exp_r": pooled["path_expectancy_r"],
                     "path_n": pooled["path_n_trades"],
                     "path_total_r": pooled["path_total_r"]}
                    if pooled else None),
           "bootstrap_vs_base_path0": boot,
           "paired_d_2021_r_per_base_trade":
               paired_d_2021(trades, base_path0) if len(trades) else None}
    if extra:
        rec.update(extra)
    return rec


# ------------------------------------------------------------- main
TRIAL_CONFIGS = {
    "T1_tilt_on_base": {"batch": "batch3", "trial": "T1",
                        "train": "loose long pool, recency half-life 3y",
                        "score": "base long CPCV purge20 embargo28",
                        "target": "winsorized R clip(-4,4)",
                        "models": "ridge+ET 5-seed",
                        "weight": "0.75+0.5*rank in trailing-3y base"},
    "T2_trail_by_lifetime": {"batch": "batch3", "trial": "T2",
                             "trail_mult_atr24_by_tercile": [2.5, 3.0, 4.0],
                             "ratchet_only": True},
    "T3_time_stop": {"batch": "batch3", "trial": "T3",
                     "stale_hours": "clip(1.5*q50*6,48,96)",
                     "stale_r": 0.5},
    "T2T3_combine": {"batch": "batch3", "trial": "T2+T3 combine",
                     "only_if": "T2 and T3 both pass"},
    "T4_washout_1h": {"batch": "batch3", "trial": "T4", "clock": "1h",
                      "eligibility": "depth>=90th pct trailing-3y",
                      "signature": "StochK<20 cross up D + volz168>0.8 "
                                   "+ HA flip within 2 bars",
                      "risk_per_r": 0.0025, "cooldown_h": 24,
                      "exclude": "2026-12-18 (outside dev)"},
    "T4b_washout_fast_exit": {"batch": "batch3", "trial": "T4b",
                              "stale_hours": 36,
                              "only_if": "P3 fwd72 drift>0 and T4 exp<=0"},
    "T5_shorts_E_slow_daily": {"batch": "batch3", "trial": "T5",
                               "entry": "daily close < prior100d low "
                                        "close, short next open",
                               "exit": "daily close > prior20d high "
                                       "close next open, or 3xATR14d stop",
                               "risk_per_r": 0.0025, "pyramid": False},
    "T6_shorts_A_hurdle3": {"batch": "batch3", "trial": "T6",
                            "spec": "S0 with hurdle>=3", "size_frac": 0.5},
}


def main() -> dict:
    CACHE.mkdir(parents=True, exist_ok=True)
    load_all()
    cpcv_setup()
    duration_dataset()
    washout_prep()
    shorts_prep()
    daily_prep()
    _ts("data loaded")
    print("SPEC HASHES (pre-registered before evaluation):", flush=True)
    for k, cfgd in TRIAL_CONFIGS.items():
        print(f"  {k}: {config_hash(cfgd)}", flush=True)

    # base reproduction + simulator validation (stop on mismatch)
    pooled_base, base_path0, _ = evaluate_cpcv(base_long_builder)
    cand = G["pools"]["base"]["cand"]
    long_idx = np.where(cand["side"].to_numpy() == 1)[0]
    base_full, base_blocked = Sim(
        G["dev_bars"], replace(G["cfg"], allow_shorts=False)).run(
            cand_signals("base", long_idx))
    validation = validate_sim(base_path0, base_full)
    _ts(f"sanity OK base path0 {validation['base_path0']}")

    # precompute placebo inputs BEFORE forking workers (G is fork-copied)
    _feats = G["feats"]
    _entry_q = pd.PeriodIndex(pd.to_datetime(base_full["decision_time"]),
                              freq="Q")
    _dec_q = pd.PeriodIndex(_feats.index, freq="Q")
    G["p0_quarters"] = {str(q): (_feats.index[_dec_q == q],
                                 int((_entry_q == q).sum()))
                        for q in sorted(set(_entry_q))}
    _wash = G["wash"]
    _sig_times = G["dev_bars"].index[_wash["signature"].to_numpy(bool)]
    _elig_times = G["dev_bars"].index[_wash["eligible"].to_numpy(bool)]
    G["wash_elig_times"], G["wash_k"] = _elig_times, int(len(_sig_times))
    _sig_q = pd.PeriodIndex(_sig_times, freq="Q")
    _elig_q = pd.PeriodIndex(_elig_times, freq="Q")
    G["wash_quarters"] = {str(q): (_elig_times[_elig_q == q],
                                   int((_sig_q == q).sum()))
                          for q in sorted(set(_sig_q))}
    _sh = G["shorts"]
    _mask6 = _sh["mirrored_short"] & _sh["gate_dec"] & (_sh["hurdle"] >= 3)
    G["short_placebo_pool"] = np.where(
        _sh["gate_dec"] & (_sh["hurdle"] >= 3))[0]
    G["short_placebo_k"] = int(_mask6.sum())
    _daily = G["daily"]
    _dev_day = (_daily.index >= DESIGN_START) & (_daily.index < G["lock"])
    _sig_days = np.where((_dev_day & (_daily["close"]
                                      < _daily["prior100_low_close"])
                          .fillna(False)).to_numpy(bool))[0]
    G["daily_placebo_pool"] = np.where(
        np.asarray(_dev_day, bool)
        & _daily["atr14"].notna().to_numpy())[0]
    G["daily_placebo_k"] = int(len(_sig_days))
    pool = mp.get_context("fork").Pool(4)
    results = {"batch": "batch3", "date": "2026-12-19",
               "spec": "claude-round5-converged-2026-12-19.md",
               "dev": [str(G["feats"].index.min()),
                       str(G["feats"].index.max())],
               "lockbox_start": str(G["lock"]), "lockbox_read": False,
               "production_or_seated_changes": "none",
               "washout_exclusion_note": "2026-12-18 is after dev end "
                                        "(2026-06-18) / in lockbox; no "
                                        "dev signal can be that event; "
                                        "date filter applied anyway",
               "spec_hashes": {k: config_hash(v)
                               for k, v in TRIAL_CONFIGS.items()},
               "validation": validation,
               "base_cpcv": {"median_exp_r":
                             pooled_base["median_expectancy_r"],
                             "paths_positive":
                             pooled_base["paths_positive"]},
               "pre_gates": {}, "trials": {}, "gated_off": {}}

    # ---- free pre-gates P0-P5 (checkpoint cache: deterministic,
    # written by the first completed pre-gate pass)
    _pg_cache = CACHE / "pre_gates.json"
    if _pg_cache.exists():
        results["pre_gates"] = json.loads(_pg_cache.read_text())
        _ts("pre-gates from checkpoint cache")
    else:
        results["pre_gates"]["P0_placebo"] = pregate_p0(pool, base_full)
        _ts(f"P0 adj2021={results['pre_gates']['P0_placebo']['placebo_adj_exp2021_r']:.4f} "
            f"decision={results['pre_gates']['P0_placebo']['decision']}")
        results["pre_gates"]["P1_drift"] = pregate_p1()
        results["pre_gates"]["P2_duration_link"] = pregate_p2()
        _ts(f"P2 unlock={results['pre_gates']['P2_duration_link']['unlock_T2_T3']} "
            f"{results['pre_gates']['P2_duration_link']['direction']}")
        results["pre_gates"]["P3_washout_event"] = pregate_p3()
        results["pre_gates"]["P4_short_funnel"] = pregate_p4()
        p5, ameta_path0 = pregate_p5(pool, base_path0)
        results["pre_gates"]["P5_base_vs_ameta"] = p5
        _ts("pre-gates done")
        # checkpoint pre-gates before trials
        (CACHE / "pre_gates.json").write_text(
            json.dumps(results["pre_gates"], indent=1, default=str))

    p0_freeze = results["pre_gates"]["P0_placebo"]["decision"] == \
        "freeze_T1_T3"
    p2_unlock = results["pre_gates"]["P2_duration_link"]["unlock_T2_T3"]
    trials_run = []  # (key, record) in ledger order

    # ---- T1 tilt-on-base
    if p0_freeze:
        results["gated_off"]["T1_tilt_on_base"] = \
            "P0 placebo-adj 2021+ <=0 freezes T1-T3"
    else:
        cache = CACHE / "tilt_fits.pkl"
        if cache.exists():
            tilt = pickle.loads(cache.read_bytes())
        else:
            tilt = {si: (tl, pred, mult, ntr, nref)
                    for si, tl, pred, mult, ntr, nref
                    in pool.map(_tilt_fit_task, range(66))}
            cache.write_bytes(pickle.dumps(tilt))
        # rank-IC on path0 test candidates vs label R
        ic_rows = []
        for si in G["path0_ids"]:
            tl, pred, mult, ntr, nref = tilt[si]
            for ci, p in zip(tl, pred):
                if not cand["truncated"].iloc[ci]:
                    ic_rows.append({"time": cand["time"].iloc[ci],
                                    "pred": float(p),
                                    "r": float(cand["r"].iloc[ci])})
        icdf = pd.DataFrame(ic_rows)
        from scipy import stats as _st
        ic_obs = float(_st.spearmanr(icdf["pred"], icdf["r"]).statistic)
        rng = np.random.default_rng(20261219)
        pred_rank = _st.rankdata(icdf["pred"])
        years = icdf["time"].dt.year.to_numpy()
        null_ic = []
        rvals = icdf["r"].to_numpy(float)
        for _ in range(2000):
            perm = rvals.copy()
            for y in np.unique(years):
                m = years == y
                perm[m] = rng.permutation(perm[m])
            null_ic.append(np.corrcoef(pred_rank,
                                       _st.rankdata(perm))[0, 1])
        ic_p = float((1 + (np.array(null_ic) >= ic_obs).sum()) / 2001)

        def tilt_builder(si, te):
            tl, pred, mult, ntr, nref = tilt[si]
            return cand_signals("base", tl), mult
        # evaluate with R scaling by multiplier (sig_idx = cand idx)
        split_trades = []
        sim = Sim(G["dev_bars"], replace(G["cfg"], allow_shorts=False))
        for si in range(66):
            sig, mult = tilt_builder(si, None)
            trades, _ = sim.run(sig)
            if len(trades):
                m = trades["sig_idx"].map(mult)
                assert m.notna().all()
                trades = trades.copy()
                trades["r_multiple"] = trades["r_multiple"] * m.to_numpy()
                trades["net_pnl"] = trades["net_pnl"] * m.to_numpy()
                trades["tilt_m"] = m.to_numpy()
            split_trades.append(trades)
        pooled = pool_paths([[split_trades[i] for i in p]
                             for p in G["paths"]])
        path0 = pd.concat([split_trades[i] for i in G["path0_ids"]
                           if len(split_trades[i])], ignore_index=True)
        rec = trial_record("T1_tilt_on_base",
                           "batch3 T1 tilt-on-base (train loose longs "
                           "half-life3y, score base, winsor +-4)",
                           TRIAL_CONFIGS["T1_tilt_on_base"], path0,
                           base_path0, pooled=pooled,
                           extra={"rank_ic_base_path0": ic_obs,
                                  "rank_ic_null_p": ic_p,
                                  "rank_ic_n": int(len(icdf)),
                                  "train_n_median": float(np.median(
                                      [v[3] for v in tilt.values()])),
                                  "tilt_m_mean_path0": float(
                                      path0["tilt_m"].mean()),
                                  "exposure_cap_potential_binding": int(
                                      ((path0["tranches"] == 3)
                                       & (path0["r_frac"]
                                          < 0.02 * path0["tilt_m"]))
                                      .sum())})
        boot_share = rec["bootstrap_vs_base_path0"]["boot_share_gt0"]
        rec["bar"] = {
            "boot_ge_0.90": bool(boot_share >= 0.90),
            "paired_d2021_ge_0": bool(
                rec["paired_d_2021_r_per_base_trade"] >= 0),
            "top_le_35pct": bool(rec["stats"]["full"]["top_share"]
                                 is not None
                                 and rec["stats"]["full"]["top_share"]
                                 <= 0.35),
            "rank_ic_gt0_p_lt_0.10": bool(ic_obs > 0 and ic_p < 0.10)}
        rec["bar_pass"] = bool(all(rec["bar"].values()))
        rec["crown"] = crown_ruling(rec["stats"], boot_share, ic_p)
        trials_run.append(("T1_tilt_on_base", rec))
        _ts(f"T1 boot={boot_share:.3f} ic={ic_obs:.3f} p={ic_p:.3f} "
            f"bar={rec['bar_pass']}")

    # ---- T2/T3 duration exits
    t2_pass = t3_pass = False
    if p0_freeze:
        results["gated_off"]["T2_trail_by_lifetime"] = \
            "P0 freeze T1-T3"
        results["gated_off"]["T3_time_stop"] = "P0 freeze T1-T3"
    elif not p2_unlock:
        results["gated_off"]["T2_trail_by_lifetime"] = \
            "P2 duration link not monotone sign-stable"
        results["gated_off"]["T3_time_stop"] = \
            "P2 duration link not monotone sign-stable"
    else:
        dur_preds = duration_split_preds(pool)

        def dur_builder(mode):
            def builder(si, te):
                d = dur_preds[si]
                tl, pred, cuts = d["test_long"], d["pred_test"], \
                    d["cutoffs"]
                terc = np.digitize(pred, cuts)
                atr24 = G["atr24_dec"][cand["pos"].to_numpy(int)[tl]]
                if mode in ("trail", "combine"):
                    mult = np.array([2.5, 3.0, 4.0])[terc]
                    trail_dists = mult * atr24
                else:
                    trail_dists = 2.0 * G["aux"]["atr"].loc[
                        cand["time"].iloc[tl]].to_numpy(float)
                if mode in ("timestop", "combine"):
                    stale = np.clip(1.5 * pred * 6.0, 48.0, 96.0)
                else:
                    stale = np.full(len(tl), 96.0)
                return cand_signals("base", tl,
                                    trail_dists=trail_dists,
                                    stale_arr=stale)
            return builder
        for key, mode, desc in (
                ("T2_trail_by_lifetime", "trail",
                 "batch3 T2 trail 2.5/3/4xATR24 by lifetime tercile"),
                ("T3_time_stop", "timestop",
                 "batch3 T3 time-stop clip(1.5*q50*6h,48,96)")):
            pooled, path0, _ = evaluate_cpcv(dur_builder(mode))
            rec = trial_record(key, desc, TRIAL_CONFIGS[key], path0,
                               base_path0, pooled=pooled)
            boot_share = rec["bootstrap_vs_base_path0"]["boot_share_gt0"]
            rec["bar"] = {
                "boot_ge_0.90": bool(boot_share >= 0.90),
                "paired_d2021_ge_-0.02": bool(
                    rec["paired_d_2021_r_per_base_trade"] >= -0.02)}
            rec["bar_pass"] = bool(all(rec["bar"].values()))
            # no placebo spec'd for T2/T3: crown placebo leg uses
            # paired boot complement as null proxy? NO - mark p None
            rec["crown"] = crown_ruling(rec["stats"], boot_share, None)
            trials_run.append((key, rec))
            _ts(f"{key} boot={boot_share:.3f} bar={rec['bar_pass']}")
            if key.startswith("T2"):
                t2_pass = rec["bar_pass"]
            else:
                t3_pass = rec["bar_pass"]
        if t2_pass and t3_pass:
            pooled, path0, _ = evaluate_cpcv(dur_builder("combine"))
            rec = trial_record("T2T3_combine",
                               "batch3 T2+T3 combine (both passed)",
                               TRIAL_CONFIGS["T2T3_combine"], path0,
                               base_path0, pooled=pooled)
            boot_share = rec["bootstrap_vs_base_path0"]["boot_share_gt0"]
            rec["bar"] = {"boot_ge_0.90": bool(boot_share >= 0.90),
                          "paired_d2021_ge_-0.02": bool(
                              rec["paired_d_2021_r_per_base_trade"]
                              >= -0.02)}
            rec["bar_pass"] = bool(all(rec["bar"].values()))
            rec["crown"] = crown_ruling(rec["stats"], boot_share, None)
            trials_run.append(("T2T3_combine", rec))
        else:
            results["gated_off"]["T2T3_combine"] = \
                "combine only if both T2 and T3 pass"

    # ---- T4 washout
    wash = G["wash"]
    sig_times = G["dev_bars"].index[wash["signature"].to_numpy(bool)]
    elig_times = G["dev_bars"].index[wash["eligible"].to_numpy(bool)]
    G["wash_elig_times"] = elig_times
    G["wash_k"] = int(len(sig_times))
    wq = {}
    sig_q = pd.PeriodIndex(sig_times, freq="Q")
    elig_q = pd.PeriodIndex(elig_times, freq="Q")
    for q in sorted(set(sig_q)):
        wq[str(q)] = (elig_times[elig_q == q], int((sig_q == q).sum()))
    G["wash_quarters"] = wq
    wash_cfg = replace(G["cfg"], allow_shorts=False,
                       cooldown_hours=24.0, force_close_end=True)

    def run_washout(stale_hours):
        sig = washout_signals(sig_times, stale_hours=stale_hours)
        trades, blocked = Sim(G["dev_bars"], wash_cfg).run(sig)
        return trades, blocked, len(sig)
    t4_trades, t4_blocked, t4_nsig = run_washout(96.0)
    draws_e = pool.map(_placebo_wash_task,
                       [(s, "eligible") for s in range(1000)])
    draws_q = pool.map(_placebo_wash_task,
                       [(s, "quarter") for s in range(1000)])
    obs4 = _placebo_summary(t4_trades)
    plac_exp_e = float(np.nanmean([d["exp_r"] for d in draws_e]))
    p_drift = placebo_p(draws_q, obs4["total_r"])
    rec = trial_record("T4_washout_1h",
                       "batch3 T4 washout reversal 1h long-only",
                       TRIAL_CONFIGS["T4_washout_1h"], t4_trades,
                       base_path0, boot_vs_base=False,
                       extra={"signals": int(t4_nsig),
                              "blocked": t4_blocked,
                              "placebo_eligible_exp_r_mean": plac_exp_e,
                              "placebo_adj_exp_r": (
                                  obs4["exp_r"] - plac_exp_e
                                  if obs4["exp_r"] is not None else None),
                              "placebo_eligible_p_total": placebo_p(
                                  draws_e, obs4["total_r"]),
                              "drift_matched_quarter_p_total": p_drift,
                              "trade_times": [str(t) for t in
                                              t4_trades["decision_time"]]
                              if len(t4_trades) else []})
    st = rec["stats"]
    rec["bar"] = {
        "n_ge_30": bool(st["full"]["n"] >= 30),
        "placebo_adj_exp_ge_0.10": bool(
            rec["placebo_adj_exp_r"] is not None
            and rec["placebo_adj_exp_r"] >= 0.10),
        "drift_matched_p_lt_0.10": bool(p_drift < 0.10),
        "p_full_ge_0.80": bool(st["crown_posterior_full"]["p_positive"]
                               is not None
                               and st["crown_posterior_full"]["p_positive"]
                               >= 0.80),
        "ex_top3_gt_0": bool(st["full"]["ex_top3_total_r"] > 0),
        "top_le_35pct": bool(st["full"]["top_share"] is not None
                             and st["full"]["top_share"] <= 0.35)}
    rec["bar_pass"] = bool(all(rec["bar"].values()))
    rec["crown"] = crown_ruling(st, None, p_drift,
                                paired_applicable=False)
    trials_run.append(("T4_washout_1h", rec))
    _ts(f"T4 n={st['full']['n']} exp={st['full']['exp_r']} "
        f"bar={rec['bar_pass']}")
    # fast-exit extra condition
    p3_fwd72 = results["pre_gates"]["P3_washout_event"]["signature"] \
        ["fwd72h"]["mean_pct"]
    if (p3_fwd72 is not None and p3_fwd72 > 0
            and (st["full"]["exp_r"] is None or st["full"]["exp_r"] <= 0)):
        t4b_trades, t4b_blocked, _ = run_washout(36.0)
        recb = trial_record("T4b_washout_fast_exit",
                            "batch3 T4b washout fast-exit stale36h",
                            TRIAL_CONFIGS["T4b_washout_fast_exit"],
                            t4b_trades, base_path0, boot_vs_base=False,
                            extra={"blocked": t4b_blocked,
                                   "condition": {"p3_fwd72_mean_pct":
                                                 p3_fwd72,
                                                 "t4_exp_r":
                                                 st["full"]["exp_r"]}})
        stb = recb["stats"]
        recb["bar"] = {"n_ge_30": bool(stb["full"]["n"] >= 30),
                       "exp_gt_0": bool(stb["full"]["exp_r"] is not None
                                        and stb["full"]["exp_r"] > 0)}
        recb["bar_pass"] = bool(all(recb["bar"].values()))
        recb["crown"] = crown_ruling(stb, None, None,
                                     paired_applicable=False)
        trials_run.append(("T4b_washout_fast_exit", recb))
    else:
        results["gated_off"]["T4b_washout_fast_exit"] = (
            f"condition unmet: P3 fwd72 mean%={p3_fwd72}, "
            f"T4 exp={st['full']['exp_r']}")

    # ---- T5 shorts E
    daily = G["daily"]
    dev_day_mask = (daily.index >= DESIGN_START) & (daily.index < G["lock"])
    sig_mask = dev_day_mask & (daily["close"]
                               < daily["prior100_low_close"]).fillna(False)
    sig_days = np.where(sig_mask.to_numpy(bool))[0]
    t5_trades, t5_blocked = daily_short_sim(sig_days.tolist())
    pool_days = np.where(np.asarray(dev_day_mask, bool)
                         & daily["atr14"].notna().to_numpy())[0]
    G["daily_placebo_pool"], G["daily_placebo_k"] = pool_days, len(sig_days)
    draws5 = pool.map(_placebo_daily_task, range(1000))
    obs5 = _placebo_summary(t5_trades)
    p5_placebo = placebo_p(draws5, obs5["total_r"])
    merged = G["shorts"]["merged_episodes"]
    ep_totals, buckets = {}, {}
    for i, (a, b) in enumerate(merged):
        m = ((pd.to_datetime(t5_trades["decision_time"]) >= a)
             & (pd.to_datetime(t5_trades["decision_time"]) <= b
                + pd.Timedelta(days=1))).to_numpy() \
            if len(t5_trades) else np.array([], bool)
        ep_totals[str(i)] = {"start": str(a.date()), "end": str(b.date()),
                             "n": int(m.sum()),
                             "total_r": float(
                                 t5_trades["r_multiple"].to_numpy()[m].sum())
                             if m.sum() else 0.0}
        buckets[str(i)] = m
    if len(t5_trades):
        outside = ~np.logical_or.reduce(list(buckets.values())) \
            if buckets else np.ones(len(t5_trades), bool)
    else:
        outside = np.array([], bool)
    if outside.sum():
        buckets["outside"] = outside
        ep_totals["outside"] = {
            "n": int(outside.sum()),
            "total_r": float(t5_trades["r_multiple"]
                             .to_numpy()[outside].sum())}
    loeo = {}
    r5 = t5_trades["r_multiple"].to_numpy(float) if len(t5_trades) \
        else np.array([])
    for k, m in buckets.items():
        if m.sum():
            loeo[k] = float(r5[~m].sum())
    n_pos_ep = sum(1 for i in range(len(merged))
                   if ep_totals[str(i)]["total_r"] > 0)
    rec = trial_record("T5_shorts_E_slow_daily",
                       "batch3 T5 shorts E slow-daily shadow/probation",
                       TRIAL_CONFIGS["T5_shorts_E_slow_daily"], t5_trades,
                       base_path0, boot_vs_base=False,
                       extra={"signals": int(len(sig_days)),
                              "blocked": t5_blocked,
                              "placebo_p_total": p5_placebo,
                              "placebo_total_r_mean": float(np.mean(
                                  [d["total_r"] for d in draws5])),
                              "episodes": ep_totals,
                              "positive_episodes_of_6": int(n_pos_ep),
                              "loeo_total_r": loeo,
                              "probation_note": "pass = probation only, "
                                                "-1% equity/yr cap",
                              "trade_times": [str(t) for t in
                                              t5_trades["decision_time"]]
                              if len(t5_trades) else []})
    st = rec["stats"]
    rec["bar"] = {"n_ge_8": bool(st["full"]["n"] >= 8),
                  "positive_episodes_ge_4_of_6": bool(n_pos_ep >= 4),
                  "loeo_total_gt_0": bool(loeo and all(
                      v > 0 for v in loeo.values())),
                  "placebo_p_lt_0.10": bool(p5_placebo < 0.10)}
    rec["bar_pass"] = bool(all(rec["bar"].values()))
    rec["crown"] = crown_ruling(st, None, p5_placebo,
                                paired_applicable=False)
    trials_run.append(("T5_shorts_E_slow_daily", rec))
    _ts(f"T5 n={st['full']['n']} exp={st['full']['exp_r']} "
        f"p={p5_placebo:.3f} bar={rec['bar_pass']}")

    # ---- T6 shorts A hurdle>=3
    sh = G["shorts"]
    mask6 = sh["mirrored_short"] & sh["gate_dec"] & (sh["hurdle"] >= 3)
    t6_trades_raw, t6_blocked = Sim(G["dev_bars"], SHORT_CFG()).run(
        short_signals(mask6))
    t6_trades = t6_trades_raw.copy()
    if len(t6_trades):
        t6_trades["r_multiple"] = t6_trades["r_multiple"] / 0.5
    G["short_placebo_pool"] = np.where(
        sh["gate_dec"] & (sh["hurdle"] >= 3))[0]
    G["short_placebo_k"] = int(mask6.sum())
    draws6 = pool.map(_placebo_short_task, range(1000))
    obs6_full = float(t6_trades_raw["r_multiple"].sum()) \
        if len(t6_trades_raw) else 0.0
    p6 = placebo_p(draws6, obs6_full)
    rec = trial_record("T6_shorts_A_hurdle3",
                       "batch3 T6 shorts A S0 hurdle>=3 shadow/probation",
                       TRIAL_CONFIGS["T6_shorts_A_hurdle3"], t6_trades,
                       base_path0, boot_vs_base=False,
                       extra={"candidates": int(mask6.sum()),
                              "blocked": t6_blocked,
                              "r_units": "R_short = r_multiple/0.5",
                              "placebo_p_total": p6,
                              "placebo_total_r_full_mean": float(np.mean(
                                  [d["total_r"] for d in draws6]))})
    st = rec["stats"]
    rec["bar"] = {"exp_r_short_gt_0": bool(st["full"]["exp_r"] is not None
                                           and st["full"]["exp_r"] > 0),
                  "placebo_p_lt_0.10": bool(p6 < 0.10),
                  "ex_top3_ge_0": bool(st["full"]["ex_top3_total_r"] >= 0)}
    rec["bar_pass"] = bool(all(rec["bar"].values()))
    rec["crown"] = crown_ruling(st, None, p6, paired_applicable=False)
    trials_run.append(("T6_shorts_A_hurdle3", rec))
    _ts(f"T6 n={st['full']['n']} exp_short={st['full']['exp_r']} "
        f"p={p6:.3f} bar={rec['bar_pass']}")
    pool.close(); pool.join()

    results["trials"] = {k: v for k, v in trials_run}
    results["trials_run_order"] = [k for k, _ in trials_run]

    # ---- ledger append (sequential, idempotent by config hash)
    ledger = json.loads(LEDGER.read_text())
    existing_hashes = {e.get("config_hash") for e in ledger}
    appended = []
    next_id = max(e["trial_id"] for e in ledger) + 1
    for key, rec in trials_run:
        if rec["config_hash"] in existing_hashes:
            appended.append({"key": key, "skipped_existing_hash": True})
            continue
        st = rec["stats"]
        entry = {"trial_id": next_id,
                 "ts_utc": datetime.now(timezone.utc).isoformat(),
                 "description": rec["description"],
                 "config": rec["config"],
                 "config_hash": rec["config_hash"],
                 "metrics": {
                     "n": st["full"]["n"], "total_r": st["full"]["total_r"],
                     "exp_r": st["full"]["exp_r"],
                     "n2021": st["from2021"]["n"],
                     "exp2021_r": st["from2021"]["exp_r"],
                     "total2021_r": st["from2021"]["total_r"],
                     "crown_p2021": st["crown_posterior_2021"]
                     ["p_positive"],
                     "crown_pfull": st["crown_posterior_full"]
                     ["p_positive"],
                     "top_share": st["full"]["top_share"],
                     "ex_top3_total_r": st["full"]["ex_top3_total_r"],
                     "bar_pass": rec["bar_pass"], "bar": rec["bar"],
                     "crown_eligible": rec["crown"]["crown_eligible"],
                     "bootstrap_vs_base_share_gt0": (
                         rec["bootstrap_vs_base_path0"]["boot_share_gt0"]
                         if rec["bootstrap_vs_base_path0"] else None),
                     "cpcv_median_exp_r": (rec["cpcv"]["median_exp_r"]
                                           if rec["cpcv"] else None)}}
        ledger.append(entry)
        appended.append({"key": key, "trial_id": next_id})
        next_id += 1
    LEDGER.write_text(json.dumps(ledger, indent=1))
    results["ledger"] = {"before": 47, "appended": appended,
                         "after": len(ledger),
                         "max_trial_id": max(e["trial_id"] for e in ledger)}
    results["seat_recommendation_inputs"] = {
        "p0_decision": results["pre_gates"]["P0_placebo"]["decision"],
        "note": "seat move to ungated base is Kass call with P0/P5 "
                "attached; no seat change in batch 3"}
    (OUT_DIR / "batch3.json").write_text(
        json.dumps(results, indent=1, default=str))
    (OUT_DIR / "batch3.md").write_text(render_md(results))
    _ts(f"done ledger {results['ledger']}")
    return results


def _f(x, nd=3):
    return "—" if x is None else f"{x:+.{nd}f}"


def render_md(r: dict) -> str:
    p0 = r["pre_gates"]["P0_placebo"]
    p2 = r["pre_gates"]["P2_duration_link"]
    p5 = r["pre_gates"]["P5_base_vs_ameta"]
    lines = ["# Book #6 batch 3 — Claude round 5 converged", "",
             "2026-12-19. Dev 2018-01-01..2026-06-18, lockbox unread, "
             "no production/seated changes, shorts shadow/probation "
             "only. Specs hash-registered in challenger3.py docstring "
             "before evaluation. Washout exclusion 2026-12-18 is "
             "after dev end (in lockbox) — no dev signal is that "
             "event; date filter applied anyway.", "",
             f"Sanity: base path0 n={r['validation']['base_path0']['n']} "
             f"total {_f(r['validation']['base_path0']['total_r'],2)}R, "
             f"2021+ n={r['validation']['base_path0']['n2021']} exp "
             f"{_f(r['validation']['base_path0']['exp2021'])}R "
             "(batch-2 headline reproduced). Fast simulator exact vs "
             "real backtester (see batch3.json validation).", "",
             "## Free pre-gates (0 trials)", "",
             f"- **P0 placebo**: base full-dev n={p0['base_full_dev']['n']} "
             f"exp {_f(p0['base_full_dev']['exp_r'])}R, 2021+ exp "
             f"{_f(p0['base_full_dev']['exp2021_r'])}R; placebo exp "
             f"{_f(p0['placebo_exp_r_mean'])}R / 2021+ "
             f"{_f(p0['placebo_exp2021_r_mean'])}R; **placebo-adj 2021+ "
             f"{_f(p0['placebo_adj_exp2021_r'])}R** (adj full "
             f"{_f(p0['placebo_adj_exp_r'])}R), p_total="
             f"{p0['p_total_r']:.3f}, p2021={p0['p_total2021_r']:.3f}; "
             f"decision: **{p0['decision']}**. Exposure-matched B&H "
             f"R-equiv {_f(p0['exposure_matched_bh']['bh_r_equivalent_at_0.5pct'],1)}R.",
             f"- **P1 drift**: era table in json; trend-minus-uncond "
             f"2018-20 {r['pre_gates']['P1_drift']['by_era']['2018-2020']['trend_minus_uncond_pp']:+.2f}pp, "
             f"2021+ {r['pre_gates']['P1_drift']['by_era']['2021+']['trend_minus_uncond_pp']:+.2f}pp "
             "(24-bar drift).",
             f"- **P2 duration link**: direction {p2['direction']}, "
             f"unlock T2/T3 = **{p2['unlock_T2_T3']}**; tercile mean R "
             + "; ".join(f"{era} {[round(x,3) for x in v['tercile_mean_r']]} "
                         f"JT p={v['jt_perm_p_increasing']:.3f}"
                         for era, v in p2["eras"].items()) + ".",
             f"- **P3 washout event**: eligible "
             f"{r['pre_gates']['P3_washout_event']['eligible_bars']} bars, "
             f"signature {r['pre_gates']['P3_washout_event']['signature_bars']}; "
             f"signature fwd72 mean "
             f"{r['pre_gates']['P3_washout_event']['signature']['fwd72h']['mean_pct']:+.2f}%.",
             f"- **P4 short funnel**: {r['pre_gates']['P4_short_funnel']['mirrored_shorts']} "
             f"mirrored -> {r['pre_gates']['P4_short_funnel']['after_bear_gate']} gate "
             f"-> {r['pre_gates']['P4_short_funnel']['after_hurdle_ge4']} hurdle>=4 "
             f"({r['pre_gates']['P4_short_funnel']['after_hurdle_ge3']} at >=3) "
             f"-> {r['pre_gates']['P4_short_funnel']['s0_hurdle4']['trades']} trades.",
             f"- **P5 base vs A+meta**: A+meta-longonly median "
             f"{_f(p5['ameta_longonly_cpcv_median_exp_r'])}R, path0 n="
             f"{p5['ameta_path0']['full']['n']} total "
             f"{_f(p5['ameta_path0']['full']['total_r'],2)}R, 2021+ n="
             f"{p5['ameta_path0']['from2021']['n']} exp "
             f"{_f(p5['ameta_path0']['from2021']['exp_r'])}R; base path0 "
             f"total {_f(p5['base_path0']['full']['total_r'],2)}R; paired "
             f"base-A+meta boot share>0 "
             f"{p5['paired_base_minus_ameta_year_boot']['boot_share_gt0']:.3f}.",
             "", "## Trials", "",
             "| trial | n | total R | exp R | 2021+ n/exp | crown P21/Pfull | top | ex-top3 | boot/placebo | bar | crown |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for key in r["trials_run_order"]:
        t = r["trials"][key]
        st = t["stats"]
        bp = (f"boot {t['bootstrap_vs_base_path0']['boot_share_gt0']:.3f}"
              if t["bootstrap_vs_base_path0"] else
              f"p {t.get('placebo_p_total', t.get('drift_matched_quarter_p_total', float('nan'))):.3f}")
        lines.append(
            f"| {key} | {st['full']['n']} | {_f(st['full']['total_r'],2)} "
            f"| {_f(st['full']['exp_r'])} | {st['from2021']['n']}/"
            f"{_f(st['from2021']['exp_r'])} | "
            f"{st['crown_posterior_2021']['p_positive']:.3f}/"
            f"{st['crown_posterior_full']['p_positive']:.3f} | "
            f"{(st['full']['top_share'] or 0)*100:.1f}% | "
            f"{_f(st['full']['ex_top3_total_r'],2)} | {bp} | "
            f"{'PASS' if t['bar_pass'] else 'fail'} | "
            f"{'ELIGIBLE' if t['crown']['crown_eligible'] else 'no'} |")
    lines += ["", "Gated off / not run:"]
    for k, v in r["gated_off"].items():
        lines.append(f"- {k}: {v}")
    lines += ["", f"Ledger: 47 -> {r['ledger']['after']} "
              f"({r['ledger']['appended']}). No seat change; crown "
              "recorder leg (>=30d, >=95% fidelity) unmet for every "
              "trial. Full numbers: batch3.json. Code: "
              "src/book6/challenger3.py."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()

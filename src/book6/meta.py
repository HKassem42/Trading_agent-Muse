"""Book #6 stage 4: meta-labeler (candidate A primary + ML gate).

Pre-declared 2026-12-18 BEFORE any stage-4 run (design v2.1):
- Label: did the candidate trade, simulated through the real exit
  policy (backtester.candidate_trade) net of 0.15%/side fees, finish
  positive? Direction comes from the rule alone; the gate only vetoes.
- Features: 25 core + 2 gated (DVOL) + 1 gated-missing indicator.
  Median imputation fitted on train only; DVOL is NA pre-2021, never
  backfilled.
- Models: ridge logistic (L2, C=1) + ExtraTrees (80 trees x 5-seed bag,
  min_samples_leaf=10, max_features=sqrt), each 5-seed bootstrap bag,
  probability-averaged. GBM (HistGradientBoosting) joins the blend
  ONLY if its inner-OOF log-loss improves on ridge+ET by >= 0.002
  (checked on train-only inner folds before any outer evaluation).
- Uniqueness weights (Lopez de Prado): 1 / mean concurrency of the
  candidate's simulated trade span, normalized to mean 1, recomputed
  inside every training subset.
- Robustness: features clipped to train [0.5, 99.5] percentiles,
  ridge inputs additionally z-clipped at +/-5 (amendment 2026-12-18:
  unclipped standardized outliers under regime shift saturated the
  ridge, Platt collapsed q to ~0, gate passed 0/758 — a degeneracy
  bug, fixed before any PnL outcome was examined; threshold,
  coverage, models unchanged).
- Calibration: Platt (research notes: Platt for <1000 events), fitted
  on purged inner-OOF predictions only — never on test, never in-sample.
- Gate: trade only if calibrated q > max(p_break + 0.04, q88), where
  p_break is the break-even win rate from train candidate R multiples
  and q88 is the 88th percentile of calibrated inner-OOF q (the
  pre-declared 12% coverage quantile, "best 1 in 8 setups"). Neither
  number is ever tuned on PnL or test data.
- Inner OOF: 5 contiguous time folds; inner-train drops candidates
  whose label span crosses the fold (label-overlap purge), candidates
  deciding within 5d before the fold (purge 20 decision bars), and
  within 7d after it (embargo 28 bars). Outer CPCV purge/embargo is
  in book6.cpcv; stage4 additionally drops outer-train candidates
  whose simulated exit crosses a test-group start.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor,
                              HistGradientBoostingClassifier)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss, roc_auc_score

# Speed: sklearn's BaseEnsemble._make_estimator clones the tree
# prototype via get_params() (inspect.signature) for EVERY tree —
# ~40% of ExtraTrees fit time at our n. Fast path caches the merged
# parameter dict on the forest instance and constructs trees
# directly; params and RNG draws (_set_random_states) are identical,
# predictions bit-identical (test-pinned in
# tests/test_book6_challenger1.py). Guarded: any sklearn internals
# change falls back to stock behavior.
try:
    import sklearn.ensemble._base as _ens_base

    _stock_make_estimator = _ens_base.BaseEnsemble._make_estimator

    def _fast_make_estimator(self, append=True, random_state=None):
        params = self.__dict__.get("_fast_tree_params")
        if params is None:
            params = self.estimator_.get_params(deep=False)
            params.update({p: getattr(self, p)
                           for p in self.estimator_params})
            self.__dict__["_fast_tree_params"] = params
        est = self.estimator_.__class__(**params)
        if random_state is not None:
            _ens_base._set_random_states(est, random_state)
        if append:
            self.estimators_.append(est)
        return est

    _ens_base.BaseEnsemble._make_estimator = _fast_make_estimator
except Exception:  # pragma: no cover - stock sklearn behavior
    _stock_make_estimator = None

COVERAGE = 0.12
MARGIN = 0.04
SEEDS = (0, 1, 2, 3, 4)
PURGE_DAYS = 5.0     # 20 decision bars
EMBARGO_DAYS = 7.0   # 28 decision bars


# ------------------------------------------------------------ pure helpers
def uniqueness_weights(starts, ends) -> np.ndarray:
    """1/mean-concurrency over each span, normalized to mean 1."""
    # float hours (int64 ns overflow/rounding broke zero-hold spans:
    # exit in the entry bar -> exit_time == decision_time -> avg
    # concurrency 0 -> one weight dominated every fit, 2026-12-18).
    # Minimum span 1h: the position was alive during its exit bar.
    s_ns = pd.to_datetime(pd.Series(list(starts))).to_numpy(
        dtype="datetime64[ns]").astype(np.int64)
    e_ns = pd.to_datetime(pd.Series(list(ends))).to_numpy(
        dtype="datetime64[ns]").astype(np.int64)
    s = (s_ns - s_ns.min()) / 3.6e12
    e = np.maximum((e_ns - s_ns.min()) / 3.6e12, s + 1.0)
    pts = np.unique(np.concatenate([s, e]))
    # concurrency on each elementary segment [pts[i], pts[i+1])
    mid = (pts[:-1] + pts[1:]) / 2
    conc = ((s[None, :] <= mid[:, None]) & (mid[:, None] < e[None, :])
            ).sum(axis=1).astype(float)
    seg_len = np.diff(pts).astype(float)
    w = np.empty(len(s))
    for i in range(len(s)):
        m = (pts[:-1] >= s[i]) & (pts[1:] <= e[i])
        avg_conc = float((conc[m] * seg_len[m]).sum() / seg_len[m].sum())
        w[i] = 1.0 / max(avg_conc, 1e-9)
    return w / w.mean()


def p_break(r_multiples) -> float:
    """Break-even win probability given avg win / avg loss in R."""
    r = np.asarray(r_multiples, float)
    wins, losses = r[r > 0], r[r <= 0]
    if len(wins) == 0:
        return 1.0
    if len(losses) == 0:
        return 0.0
    w, l = wins.mean(), -losses.mean()
    return float(l / (w + l))


def gate_threshold(p_break_: float, margin: float, q_quantile: float) -> float:
    return float(max(p_break_ + margin, q_quantile))


def coverage_quantile(oof_q, coverage: float = COVERAGE) -> float:
    return float(np.quantile(np.asarray(oof_q, float), 1.0 - coverage))


def apply_gate(q, threshold: float) -> np.ndarray:
    return np.asarray(q, float) > threshold


def drop_label_overlap(decisions, exits, intervals) -> np.ndarray:
    """Keep mask: drop candidates deciding before an interval start
    whose simulated exit reaches into/ past that start (their label
    reads test-period prices)."""
    dec = pd.to_datetime(pd.Series(list(decisions)))
    ex = pd.to_datetime(pd.Series(list(exits)))
    keep = np.ones(len(dec), bool)
    for start, _end in intervals:
        start = pd.Timestamp(start)
        keep &= ~((dec < start) & (ex >= start)).to_numpy()
    return keep


def shuffled_labels(y, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).permutation(np.asarray(y))


# --------------------------------------------------------------- imputation
def fit_imputer(X) -> np.ndarray:
    X = np.asarray(X, float)
    med = np.nanmedian(X, axis=0)
    return np.where(np.isnan(med), 0.0, med)


def apply_imputer(medians, X) -> np.ndarray:
    X = np.asarray(X, float).copy()
    idx = np.where(np.isnan(X))
    X[idx] = np.take(medians, idx[1])
    return X


# -------------------------------------------------------------- calibration
def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_platt(q, y, sample_weight=None) -> dict:
    """Platt scaling on logit(q). Single-class labels -> identity."""
    y = np.asarray(y, int)
    if len(np.unique(y)) < 2:
        return {"a": 1.0, "b": 0.0}
    lr = LogisticRegression(C=1e6, max_iter=1000)
    lr.fit(_logit(q).reshape(-1, 1), y, sample_weight=sample_weight)
    return {"a": float(lr.coef_[0][0]), "b": float(lr.intercept_[0])}


def apply_platt(cal: dict, q) -> np.ndarray:
    z = cal["a"] * _logit(q) + cal["b"]
    return 1.0 / (1.0 + np.exp(-z))


# ------------------------------------------------------------------- models
def _make_model(kind: str, seed: int):
    if kind == "ridge":
        return LogisticRegression(C=1.0, max_iter=1000)
    if kind == "et":
        return ExtraTreesClassifier(n_estimators=80, min_samples_leaf=10,
                                    max_features="sqrt", n_jobs=1,
                                    random_state=seed)
    if kind == "gbm":
        return HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
            min_samples_leaf=20, l2_regularization=1.0, random_state=seed)
    raise ValueError(kind)


def _fit_blend(X, y, w, models, seeds):
    """Fit imputer/scaler + bagged models on one training subset."""
    med = fit_imputer(X)
    Xi = apply_imputer(med, X)
    clip_lo, clip_hi = np.percentile(Xi, [0.5, 99.5], axis=0)
    Xi = np.clip(Xi, clip_lo, clip_hi)
    mu, sd = Xi.mean(axis=0), Xi.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    fitted = []
    n = len(y)
    for kind in models:
        for seed in seeds:
            rng = np.random.default_rng(10_000 + seed)
            boot = rng.integers(0, n, n)
            if len(np.unique(y[boot])) < 2:
                boot = np.arange(n)
            Xb = np.clip((Xi[boot] - mu) / sd, -5, 5) \
                if kind == "ridge" else Xi[boot]
            m = _make_model(kind, seed)
            m.fit(Xb, y[boot], sample_weight=w[boot])
            fitted.append((kind, m))
    return {"medians": med, "mu": mu, "sd": sd, "models": fitted,
            "clip_lo": clip_lo, "clip_hi": clip_hi,
            "kinds": tuple(models)}


def _predict_blend(blend, X) -> np.ndarray:
    Xi = np.clip(apply_imputer(blend["medians"], X),
                 blend["clip_lo"], blend["clip_hi"])
    per_kind: dict[str, list] = {}
    for kind, m in blend["models"]:
        Xp = np.clip((Xi - blend["mu"]) / blend["sd"], -5, 5) \
            if kind == "ridge" else Xi
        per_kind.setdefault(kind, []).append(m.predict_proba(Xp)[:, 1])
    kind_means = [np.mean(v, axis=0) for v in per_kind.values()]
    return np.mean(kind_means, axis=0)


# --------------------------------------------------------------------- gate
def _inner_oof(X, y, dec, exit_, models, seeds, n_folds=5):
    """Purged contiguous-fold OOF raw probabilities for the train set."""
    n = len(y)
    edges = np.linspace(0, n, n_folds + 1).round().astype(int)
    oof = np.full(n, np.nan)
    dec = pd.to_datetime(pd.Series(list(dec))).reset_index(drop=True)
    exit_ = pd.to_datetime(pd.Series(list(exit_))).reset_index(drop=True)
    for f in range(n_folds):
        test_idx = np.arange(edges[f], edges[f + 1])
        if len(test_idx) == 0:
            continue
        t0, t1 = dec.iloc[test_idx[0]], dec.iloc[test_idx[-1]]
        keep = np.ones(n, bool)
        keep[test_idx] = False
        keep &= drop_label_overlap(dec, exit_, [(t0, t1)])
        keep &= ~((dec >= t0 - pd.Timedelta(days=PURGE_DAYS))
                  & (dec < t0)).to_numpy()
        keep &= ~((dec > t1)
                  & (dec <= t1 + pd.Timedelta(days=EMBARGO_DAYS))).to_numpy()
        tr = np.where(keep)[0]
        w = uniqueness_weights(dec.iloc[tr], exit_.iloc[tr])
        blend = _fit_blend(X[tr], y[tr], w, models, seeds)
        oof[test_idx] = _predict_blend(blend, X[test_idx])
    return oof


def fit_gate(X, y, r, decisions, exits, models=("ridge", "et"),
             seeds=SEEDS, coverage=COVERAGE, margin=MARGIN) -> dict:
    """Fit the full meta-gate on TRAIN candidates only.

    X rows must be chronological. Returns everything predict_gate and
    the audit trail need; threshold/p_break/quantile are train-only.
    """
    X = np.asarray(X, float)
    y = np.asarray(y, int)
    r = np.asarray(r, float)
    dec = pd.to_datetime(pd.Series(list(decisions))).reset_index(drop=True)
    exit_ = pd.to_datetime(pd.Series(list(exits))).reset_index(drop=True)
    assert dec.is_monotonic_increasing, "candidates must be chronological"
    w = uniqueness_weights(dec, exit_)
    oof_raw = _inner_oof(X, y, dec, exit_, models, seeds)
    ok = ~np.isnan(oof_raw)
    cal = fit_platt(oof_raw[ok], y[ok], sample_weight=w[ok])
    oof_cal = apply_platt(cal, oof_raw)
    pb = p_break(r)
    qq = coverage_quantile(oof_cal[ok], coverage)
    blend = _fit_blend(X, y, w, models, seeds)
    auc = float(roc_auc_score(y[ok], oof_raw[ok])) \
        if len(np.unique(y[ok])) == 2 else None
    return {
        "blend": blend, "calibration": cal,
        "p_break": pb, "q_quantile": qq,
        "threshold": gate_threshold(pb, margin, qq),
        "coverage": coverage, "margin": margin, "models": tuple(models),
        "oof_raw": oof_raw, "oof_cal": oof_cal, "oof_auc": auc,
        "oof_logloss_raw": float(log_loss(y[ok], np.clip(oof_raw[ok],
                                                         1e-6, 1 - 1e-6))),
        "oof_logloss_cal": float(log_loss(y[ok], np.clip(oof_cal[ok],
                                                         1e-6, 1 - 1e-6))),
        "n_train": int(len(y)), "train_win_rate": float(y.mean()),
    }


def predict_gate(gate: dict, X) -> np.ndarray:
    """Calibrated q for new candidate rows."""
    raw = _predict_blend(gate["blend"], np.asarray(X, float))
    return apply_platt(gate["calibration"], raw)


# ------------------------------------------------- regression meta (batch 1)
# Pre-declared 2026-12-18 in book6.challenger1 docstring BEFORE any
# challenger-batch-1 run: predict clipped R instead of binary win.
# Same imputer/clip/scaler/uniqueness/inner-OOF machinery as the binary
# gate; learners Ridge(alpha=1) + ExtraTreesRegressor(80 trees,
# min_samples_leaf=10, max_features=sqrt), each 5-seed bootstrap bag,
# prediction-averaged across kinds. No Platt (target is already R).
# Gate: pred > max(hurdle_r, (1-coverage) quantile of inner-OOF pred).
REG_CLIP = (-2.0, 4.0)
REG_HURDLE_R = 0.05


def clip_r(r, lo: float = REG_CLIP[0], hi: float = REG_CLIP[1]):
    return np.clip(np.asarray(r, float), lo, hi)


def regression_threshold(hurdle_r: float, oof_pred, coverage: float) -> float:
    return float(max(hurdle_r, coverage_quantile(
        np.asarray(oof_pred, float)[~np.isnan(oof_pred)], coverage)))


def _make_reg_model(kind: str, seed: int):
    if kind == "ridge":
        return Ridge(alpha=1.0)
    if kind == "et":
        return ExtraTreesRegressor(n_estimators=80, min_samples_leaf=10,
                                   max_features="sqrt", n_jobs=1,
                                   random_state=seed)
    raise ValueError(kind)


def _fit_blend_reg(X, y, w, models, seeds):
    med = fit_imputer(X)
    Xi = apply_imputer(med, X)
    clip_lo, clip_hi = np.percentile(Xi, [0.5, 99.5], axis=0)
    Xi = np.clip(Xi, clip_lo, clip_hi)
    mu, sd = Xi.mean(axis=0), Xi.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    fitted, n = [], len(y)
    for kind in models:
        for seed in seeds:
            rng = np.random.default_rng(10_000 + seed)
            boot = rng.integers(0, n, n)
            Xb = np.clip((Xi[boot] - mu) / sd, -5, 5) \
                if kind == "ridge" else Xi[boot]
            m = _make_reg_model(kind, seed)
            m.fit(Xb, y[boot], sample_weight=w[boot])
            fitted.append((kind, m))
    return {"medians": med, "mu": mu, "sd": sd, "models": fitted,
            "clip_lo": clip_lo, "clip_hi": clip_hi, "kinds": tuple(models)}


def _predict_blend_reg(blend, X) -> np.ndarray:
    Xi = np.clip(apply_imputer(blend["medians"], X),
                 blend["clip_lo"], blend["clip_hi"])
    per_kind: dict[str, list] = {}
    for kind, m in blend["models"]:
        Xp = np.clip((Xi - blend["mu"]) / blend["sd"], -5, 5) \
            if kind == "ridge" else Xi
        per_kind.setdefault(kind, []).append(m.predict(Xp))
    return np.mean([np.mean(v, axis=0) for v in per_kind.values()], axis=0)


def _inner_oof_reg(X, y, dec, exit_, models, seeds, n_folds=5):
    """Same purged contiguous-fold OOF as _inner_oof, regression preds."""
    n = len(y)
    edges = np.linspace(0, n, n_folds + 1).round().astype(int)
    oof = np.full(n, np.nan)
    dec = pd.to_datetime(pd.Series(list(dec))).reset_index(drop=True)
    exit_ = pd.to_datetime(pd.Series(list(exit_))).reset_index(drop=True)
    for f in range(n_folds):
        test_idx = np.arange(edges[f], edges[f + 1])
        if len(test_idx) == 0:
            continue
        t0, t1 = dec.iloc[test_idx[0]], dec.iloc[test_idx[-1]]
        keep = np.ones(n, bool)
        keep[test_idx] = False
        keep &= drop_label_overlap(dec, exit_, [(t0, t1)])
        keep &= ~((dec >= t0 - pd.Timedelta(days=PURGE_DAYS))
                  & (dec < t0)).to_numpy()
        keep &= ~((dec > t1)
                  & (dec <= t1 + pd.Timedelta(days=EMBARGO_DAYS))).to_numpy()
        tr = np.where(keep)[0]
        w = uniqueness_weights(dec.iloc[tr], exit_.iloc[tr])
        blend = _fit_blend_reg(X[tr], y[tr], w, models, seeds)
        oof[test_idx] = _predict_blend_reg(blend, X[test_idx])
    return oof


def fit_gate_regression(X, r, decisions, exits, models=("ridge", "et"),
                        seeds=SEEDS, coverage=COVERAGE,
                        hurdle_r=REG_HURDLE_R) -> dict:
    """Fit regression meta-gate on TRAIN candidates only (chronological).
    Target = clip_r(r). Threshold train-only via inner OOF."""
    X = np.asarray(X, float)
    y = clip_r(r)
    dec = pd.to_datetime(pd.Series(list(decisions))).reset_index(drop=True)
    exit_ = pd.to_datetime(pd.Series(list(exits))).reset_index(drop=True)
    assert dec.is_monotonic_increasing, "candidates must be chronological"
    w = uniqueness_weights(dec, exit_)
    oof = _inner_oof_reg(X, y, dec, exit_, models, seeds)
    blend = _fit_blend_reg(X, y, w, models, seeds)
    ok = ~np.isnan(oof)
    # rank IC (Spearman) of inner-OOF pred vs clipped R, diagnostic only
    ic = float(pd.Series(oof[ok]).corr(pd.Series(y[ok]), method="spearman")) \
        if ok.sum() > 2 else None
    return {"blend": blend, "oof_pred": oof, "oof_rank_ic": ic,
            "hurdle_r": hurdle_r, "coverage": coverage,
            "threshold": regression_threshold(hurdle_r, oof, coverage),
            "models": tuple(models), "n_train": int(len(y))}


def predict_gate_regression(gate: dict, X) -> np.ndarray:
    return _predict_blend_reg(gate["blend"], np.asarray(X, float))

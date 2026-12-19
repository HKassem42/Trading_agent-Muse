"""Stage-4 meta-labeler tests — written before meta.py.

Pins: uniqueness weights (hand-computed), p_break, gate threshold
(max of break-even+margin and coverage quantile, strict >), label-span
purging (train candidate whose simulated exit crosses a test interval
start is dropped), Platt calibration monotonicity + fit-on-OOF-only API,
imputation fitted on train only, shuffled labels preserve class counts,
and that a fitted gate never sees test rows (threshold unchanged when
test features are garbled).
"""
import numpy as np
import pandas as pd
import pytest

from book6 import meta


# ---------------------------------------------------------- uniqueness
def test_uniqueness_weights_hand_computed():
    # spans [0,2), [1,3), [4,5) in hours. Concurrency: t0-1:1, 1-2:2,
    # 2-3:1, 4-5:1. avg concurrency: A=(1+2)/2=1.5, B=(2+1)/2=1.5, C=1
    starts = pd.to_datetime(["2020-01-01 00:00", "2020-01-01 01:00",
                             "2020-01-01 04:00"])
    ends = pd.to_datetime(["2020-01-01 02:00", "2020-01-01 03:00",
                           "2020-01-01 05:00"])
    w = meta.uniqueness_weights(starts, ends)
    raw = np.array([1 / 1.5, 1 / 1.5, 1.0])
    assert np.allclose(w, raw / raw.mean())
    assert w.mean() == pytest.approx(1.0)


def test_uniqueness_no_overlap_all_one():
    starts = pd.to_datetime(["2020-01-01", "2020-01-03", "2020-01-05"])
    ends = starts + pd.Timedelta(hours=6)
    assert np.allclose(meta.uniqueness_weights(starts, ends), 1.0)


# -------------------------------------------------------------- p_break
def test_p_break_hand_computed():
    # avg win +2R, avg loss -1R -> break-even win prob 1/3
    r = np.array([2.0, 2.0, -1.0, -1.0, -1.0])
    assert meta.p_break(r) == pytest.approx(1 / 3)


def test_p_break_degenerate():
    assert meta.p_break(np.array([1.0, 2.0])) == 0.0   # no losses
    assert meta.p_break(np.array([-1.0, -2.0])) == 1.0  # no wins


# ------------------------------------------------------------------ gate
def test_gate_threshold_is_max_and_strict():
    # p_break 0.40 + 4pp = 0.44; coverage quantile 0.50 binds
    t = meta.gate_threshold(p_break_=0.40, margin=0.04, q_quantile=0.50)
    assert t == pytest.approx(0.50)
    q = np.array([0.50, 0.5001, 0.49])
    assert meta.apply_gate(q, t).tolist() == [False, True, False]
    # break-even binds when quantile is lower
    t2 = meta.gate_threshold(p_break_=0.60, margin=0.04, q_quantile=0.50)
    assert t2 == pytest.approx(0.64)


def test_coverage_quantile_from_oof_only():
    oof = np.linspace(0, 1, 101)
    assert meta.coverage_quantile(oof, coverage=0.12) == \
        pytest.approx(np.quantile(oof, 0.88))


# --------------------------------------------------------- label purging
def test_drop_label_overlap():
    dec = pd.to_datetime(["2020-01-01", "2020-01-10", "2020-02-01",
                          "2020-03-01"])
    exit_ = pd.to_datetime(["2020-01-05", "2020-01-20", "2020-02-03",
                            "2020-03-02"])
    # test interval starts 2020-01-15: candidate 2 (dec Jan10, exit Jan20)
    # crosses it -> dropped. Candidate 3/4 start after -> kept by this rule
    # (CPCV train_idx already excluded the test block itself).
    keep = meta.drop_label_overlap(dec, exit_,
                                   [(pd.Timestamp("2020-01-15"),
                                     pd.Timestamp("2020-01-31"))])
    assert keep.tolist() == [True, False, True, True]


# ------------------------------------------------------------ calibration
def test_platt_monotonic_and_bounded():
    rng = np.random.default_rng(0)
    q = rng.uniform(0.05, 0.95, 400)
    y = (rng.uniform(size=400) < q).astype(int)
    cal = meta.fit_platt(q, y)
    grid = np.linspace(0.01, 0.99, 50)
    p = meta.apply_platt(cal, grid)
    assert np.all(np.diff(p) > 0)
    assert p.min() > 0 and p.max() < 1


def test_platt_degenerate_labels_identity():
    cal = meta.fit_platt(np.array([0.2, 0.8]), np.array([1, 1]))
    assert meta.apply_platt(cal, np.array([0.3]))[0] == pytest.approx(0.3)


# -------------------------------------------------------------- imputation
def test_imputer_uses_train_median_only():
    Xtr = np.array([[1.0, np.nan], [3.0, 10.0], [5.0, 20.0]])
    imp = meta.fit_imputer(Xtr)
    Xte = np.array([[np.nan, np.nan], [100.0, np.nan]])
    out = meta.apply_imputer(imp, Xte)
    assert out[0, 0] == 3.0 and out[0, 1] == 15.0 and out[1, 1] == 15.0


# ------------------------------------------------------------ shuffle null
def test_shuffled_labels_preserve_counts_and_differ():
    y = np.array([0] * 30 + [1] * 20)
    ys = meta.shuffled_labels(y, seed=7)
    assert ys.sum() == 20 and len(ys) == 50
    assert not np.array_equal(ys, y)
    assert np.array_equal(ys, meta.shuffled_labels(y, seed=7))


# ------------------------------------------------- fitted gate isolation
def _synthetic(n=300, seed=1):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 27))
    X[: n // 2, 25:] = np.nan          # gated DVOL missing early
    logit = X[:, 0] - 0.5 * X[:, 1]
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
    r = np.where(y == 1, 1.5, -1.0) + rng.normal(scale=0.1, size=n)
    dec = pd.date_range("2020-01-01", periods=n, freq="2D")
    exit_ = dec + pd.Timedelta(hours=30)
    return X, y, r, dec, exit_


def test_fit_gate_predicts_and_threshold_ignores_test():
    X, y, r, dec, exit_ = _synthetic()
    gate = meta.fit_gate(X, y, r, dec, exit_, models=("ridge", "et"),
                         seeds=(0, 1))
    q = meta.predict_gate(gate, X)
    assert q.shape == (len(X),) and np.all((q > 0) & (q < 1))
    # threshold is a train-only quantity: garbling test rows cannot move it
    t_before = gate["threshold"]
    _ = meta.predict_gate(gate, X * 100)
    assert gate["threshold"] == t_before
    assert gate["threshold"] >= gate["p_break"] + 0.04 - 1e-12
    # signal exists in synthetic: OOF AUC must beat chance clearly
    assert gate["oof_auc"] > 0.6


def test_fit_gate_inner_oof_purged_no_self_leak():
    # Pure-noise labels: OOF AUC should be near 0.5 (a leak would inflate)
    X, y, r, dec, exit_ = _synthetic()
    rng = np.random.default_rng(3)
    y_noise = rng.integers(0, 2, len(y))
    gate = meta.fit_gate(X, y_noise, r, dec, exit_,
                         models=("ridge", "et"), seeds=(0, 1))
    assert gate["oof_auc"] < 0.65


def test_outlier_feature_does_not_saturate_gate():
    # One feature with extreme regime-shift outliers in later rows:
    # unclipped standardized ridge saturates q to 0/1 and Platt
    # collapses; clipped pipeline must keep q in a sane range.
    X, y, r, dec, exit_ = _synthetic(n=400)
    X[300:, 2] *= 1000.0
    gate = meta.fit_gate(X, y, r, dec, exit_, models=("ridge", "et"),
                         seeds=(0, 1))
    q = meta.predict_gate(gate, X)
    assert q.max() < 0.99 and q.min() > 0.01
    assert np.nanmax(gate["oof_cal"]) > 0.1


def test_uniqueness_zero_hold_candidate_no_domination():
    # Stop hit in the entry bar: exit_time == decision_time. Weights
    # must stay sane — no single candidate may dominate the fit.
    starts = pd.date_range("2020-01-01", periods=50, freq="2D")
    ends = starts + pd.Timedelta(hours=30)
    ends = ends.where(np.arange(50) != 7, starts[7])  # zero-hold
    w = meta.uniqueness_weights(starts, ends)
    assert np.all(np.isfinite(w)) and w.max() < 10 * np.median(w)

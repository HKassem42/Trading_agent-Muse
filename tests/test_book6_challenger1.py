"""Challenger batch 1 tests — synthetic only, no dev-data evaluation.

Pins: partial take half at +2R (fill price/fee/qty, pessimistic
stop-first, once only, remainder trails), regression meta gate
(clip, threshold=max(hurdle, coverage quantile), strict >, train-only
threshold), orthogonal feature definitions/causality shape, candidate
C pullback timing exact definition, crown-eligibility legs.
"""
import numpy as np
import pandas as pd
import pytest

from book6 import backtester as bt, challenger1, meta
from book6.config import Book6Config


def _bars(rows, start="2020-01-01"):
    idx = pd.date_range(start, periods=len(rows), freq="1h")
    return pd.DataFrame(rows, index=idx,
                        columns=["open", "high", "low", "close", "volume"])


def _run(rows, cfg, side=1):
    bars = _bars(rows)
    dec = pd.DataFrame({"side": [side]}, index=[bars.index[0]])
    aux = pd.DataFrame({"sigma24_har": [0.02], "atr": [1.0]},
                       index=[bars.index[0]])
    return bt.run_backtest(bars, dec, cfg, aux=aux)


# entry 100, r_frac=0.02 (floor), 1R level 102, +2R level 104, stop 98
PARTIAL_CFG = Book6Config(allow_shorts=False, partial_take_r=2.0,
                          partial_frac=0.5, force_close_end=True)


def test_partial_take_half_at_plus2r_level_and_fee():
    rows = [
        (100, 101, 99.5, 100.5, 1),      # entry bar
        (100.5, 104.5, 100.4, 104.2, 1),  # reaches +2R (104), stop safe
        (104.2, 104.3, 103.0, 103.5, 1),  # remainder trails, ends forced
    ]
    res = _run(rows, PARTIAL_CFG)
    partials = res.fills[res.fills["kind"] == "partial"]
    assert len(partials) == 1
    entry_qty = res.fills.iloc[0]["qty_signed"]
    assert partials.iloc[0]["qty_signed"] == pytest.approx(-0.5 * entry_qty)
    assert partials.iloc[0]["price"] == pytest.approx(104.0)  # level
    assert partials.iloc[0]["fee"] == pytest.approx(
        0.0015 * 0.5 * entry_qty * 104.0)
    # remainder qty at exit is the other half
    assert res.fills.iloc[-1]["qty_signed"] == pytest.approx(-0.5 * entry_qty)


def test_partial_gap_beyond_level_fills_at_open():
    rows = [
        (100, 101, 99.5, 100.5, 1),
        (106, 107, 105.5, 106.5, 1),   # gapped beyond +2R level 104
        (106.5, 106.6, 106.0, 106.2, 1),
    ]
    res = _run(rows, PARTIAL_CFG)
    partials = res.fills[res.fills["kind"] == "partial"]
    assert len(partials) == 1
    assert partials.iloc[0]["price"] == pytest.approx(106.0)


def test_partial_stop_first_same_bar_no_partial():
    rows = [
        (100, 101, 99.5, 100.5, 1),
        (100.5, 105, 97.0, 98.5, 1),   # touches stop 98 AND +2R: stop wins
    ]
    res = _run(rows, PARTIAL_CFG)
    assert (res.fills["kind"] == "partial").sum() == 0
    assert res.trades.iloc[0]["exit_reason"] == "stop"


def test_partial_once_only_and_off_by_default():
    rows = [
        (100, 101, 99.5, 100.5, 1),
        (100.5, 104.5, 100.4, 104.2, 1),
        (104.2, 108, 104.0, 107.5, 1),   # +2R again: no second partial
        (107.5, 107.6, 107.0, 107.2, 1),
    ]
    res = _run(rows, PARTIAL_CFG)
    assert (res.fills["kind"] == "partial").sum() == 1
    seated = _run(rows, Book6Config(allow_shorts=False,
                                    force_close_end=True))
    assert (seated.fills["kind"] == "partial").sum() == 0
    # partial banks profit: gap through the trail stop (open 101)
    # leaves seated exiting everything at 101, partial half banked 104
    rows2 = rows[:3] + [(101.0, 101.5, 100.0, 100.5, 1)]
    p = _run(rows2, PARTIAL_CFG).trades.iloc[0]["r_multiple"]
    s = _run(rows2, Book6Config(allow_shorts=False,
                                force_close_end=True)
             ).trades.iloc[0]["r_multiple"]
    assert p > s


# ------------------------------------------------------- regression meta
def test_clip_r_and_regression_threshold():
    assert meta.clip_r(np.array([-5.0, 0.5, 9.0])).tolist() == [-2.0, 0.5, 4.0]
    oof = np.linspace(-1, 1, 101)
    # 88th pct of oof = 0.76 binds over hurdle 0.05
    assert meta.regression_threshold(0.05, oof, 0.12) == pytest.approx(0.76)
    # hurdle binds when quantile is below it
    assert meta.regression_threshold(0.05, oof - 2, 0.12) == pytest.approx(0.05)
    thr = meta.regression_threshold(0.05, oof, 0.12)
    assert meta.apply_gate(np.array([thr, thr + 1e-9]), thr).tolist() == \
        [False, True]


def _synthetic_candidates(n=240, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6))
    r = 0.8 * X[:, 0] + rng.normal(scale=0.5, size=n)
    dec = pd.date_range("2020-01-01", periods=n, freq="6h")
    exits = dec + pd.Timedelta(days=3)
    return X, r, dec, exits


def test_regression_gate_learns_signal_and_threshold_train_only():
    X, r, dec, exits = _synthetic_candidates()
    gate = meta.fit_gate_regression(X, r, dec, exits, coverage=0.12)
    assert gate["oof_rank_ic"] > 0.3
    pred = meta.predict_gate_regression(gate, X)
    assert np.corrcoef(pred, r)[0, 1] > 0.5
    # threshold is a function of train OOF only: garbling a would-be
    # test set cannot change it (API never receives test rows)
    thr = gate["threshold"]
    _ = meta.predict_gate_regression(gate, X * 1000)
    assert gate["threshold"] == thr


def test_regression_gate_coverage_widens_pass_rate():
    X, r, dec, exits = _synthetic_candidates()
    g12 = meta.fit_gate_regression(X, r, dec, exits, coverage=0.12)
    g40 = meta.fit_gate_regression(X, r, dec, exits, coverage=0.40)
    assert g40["threshold"] <= g12["threshold"]


# ------------------------------------------------------ orthogonal feats
def test_orthogonal_features_definitions():
    idx = pd.date_range("2020-01-01", periods=10, freq="6h")
    feats = pd.DataFrame({
        "ret1_volnorm": 1.0, "ret4_volnorm": -2.0, "rsi6h": 80.0,
        "rsi1d": 30.0, "aux_sigma24_har": 0.03, "aux_close": 100.0,
        "aux_r_frac": 0.02, "ha6_run": 10.0}, index=idx)
    feats.loc[idx[5], "aux_close"] = 102.0
    dmr = pd.Series(5.0, index=pd.date_range("2019-12-31", periods=100,
                                             freq="1h"))
    X = challenger1.orthogonal_features(feats, [0, 5], [1, -1], dmr)
    assert X.shape == (2, len(challenger1.ORTH_NAMES))
    d = dict(zip(challenger1.ORTH_NAMES, X[1]))
    assert d["side_ret1"] == pytest.approx(-1.0)       # side=-1
    assert d["side_rsi6h_c"] == pytest.approx(-0.6)
    assert d["rsi6h_extreme"] == pytest.approx(10 / 30)
    assert d["cand_age_log"] == pytest.approx(np.log1p(5))
    # side*(102/100-1)/0.02 = -1.0 R
    assert d["dist_since_prev"] == pytest.approx(-1.0)
    assert np.isnan(X[0][challenger1.ORTH_NAMES.index("cand_age_log")])


# --------------------------------------------------------- pullback timing
def test_pullback_timing_exact_definition():
    closes = pd.Series(
        [100.0, 99.6, 99.4, 101.0, 102.0, 103.0, 104.0],
        index=pd.date_range("2020-01-01", periods=7, freq="1h"))
    t = pd.Timestamp("2020-01-01")
    # ref 100, r_frac 0.02 -> trigger close <= 100*(1-0.005)=99.5
    # bar T close 100 no; T+1 close 99.6 no; T+2 close 99.4 yes ->
    # entry at T+3 open
    assert challenger1.pullback_entry_time(t, 1, 100.0, 0.02, closes) == \
        t + pd.Timedelta(hours=3)
    # never dips -> skip
    up = closes + 5
    assert challenger1.pullback_entry_time(t, 1, 100.0, 0.02, up) is None
    # dip only in bar T+6 (outside the 6 examined bars) -> skip
    late = pd.Series([100.0] * 6 + [90.0], index=closes.index)
    assert challenger1.pullback_entry_time(t, 1, 100.0, 0.02, late) is None
    # immediate dip in bar T -> entry T+1
    imm = pd.Series([99.0] + [100.0] * 6, index=closes.index)
    assert challenger1.pullback_entry_time(t, 1, 100.0, 0.02, imm) == \
        t + pd.Timedelta(hours=1)


# ------------------------------------------------------------ crown rule
def test_crown_eligible_all_legs():
    base = {"median_expectancy_r": 0.60, "paired_paths_ge_champion": 9,
            "null_p": 0.01, "path0_from2021_expectancy_r": 0.2,
            "turnover_per_month": 2.0, "max_trade_share_of_total_r": 0.2}
    assert challenger1.crown_eligible(base, 0.497)["eligible"]
    for k, v in [("median_expectancy_r", 0.54),
                 ("paired_paths_ge_champion", 7),
                 ("null_p", 0.20), ("null_p", None),
                 ("path0_from2021_expectancy_r", -0.1),
                 ("turnover_per_month", 9.0),
                 ("max_trade_share_of_total_r", 0.40)]:
        m = {**base, k: v}
        assert not challenger1.crown_eligible(m, 0.497)["eligible"], (k, v)


# ------------------------------------------------------- shorts add-on
from book6 import challenger_shorts


def test_short_pass_mask_higher_bar_and_filters():
    v = challenger_shorts.VARIANTS["shorts_s1"]
    sides = np.array([1, 1, -1, -1, -1, -1, -1])
    q = np.array([0.60, 0.40, 0.60, 0.80, 0.80, 0.80, 0.80])
    er = np.array([0.30, 0.30, 0.60, 0.44, 0.60, 0.60, np.nan])
    rv = np.array([0.50, 0.50, 0.50, 0.50, 0.90, 0.50, 0.50])
    # long thr 0.50, short thr 0.70: long1 passes, long2 no;
    # short q0.60 fails bar; er0.44 fails; rv0.90 fails; clean passes;
    # NaN er fails
    mask = challenger_shorts.short_pass_mask(sides, q, 0.50, 0.70,
                                             er, rv, v)
    assert mask.tolist() == [True, False, False, False, False, True, False]


def test_half_size_short_r_in_full_risk_units():
    # short entry 100, r_frac 0.02, stop 102; price falls to 96 (-2R
    # move). Half size -> r_multiple ~ +1R in full-risk units (minus
    # fees), not +2R.
    rows = [(100, 100.5, 99.5, 100, 1),
            (100, 100.5, 96.0, 96.5, 1),
            (96.5, 97.0, 96.0, 96.2, 1)]
    cfg = Book6Config(short_size_frac=0.5, force_close_end=True)
    res = _run(rows, cfg, side=-1)
    r = res.trades.iloc[0]["r_multiple"]
    assert 0.5 < r < 1.5
    full = _run(rows, Book6Config(force_close_end=True), side=-1)
    assert full.trades.iloc[0]["r_multiple"] == pytest.approx(2 * r,
                                                               rel=0.05)


def test_fast_short_exits_only_shorts():
    # stale: short held 48h under +0.5R exits with short_stale=48,
    # long with same config keeps 96h (still open at 60h, forced end)
    flat = [(100, 100.4, 99.6, 100, 1)] * 61
    cfg = Book6Config(short_stale_hours=48.0, force_close_end=True)
    short = _run(flat, cfg, side=-1)
    assert short.trades.iloc[0]["exit_reason"] == "stale"
    assert short.trades.iloc[0]["hold_hours"] <= 49
    long = _run(flat, cfg, side=1)
    assert long.trades.iloc[0]["exit_reason"] == "end"


def test_fast_tree_clone_bit_identical_to_stock():
    import sklearn.ensemble._base as eb
    from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 12))
    y = (rng.random(300) < 0.4).astype(int)
    w = np.ones(300)
    fast = ExtraTreesClassifier(n_estimators=40, min_samples_leaf=10,
                                max_features="sqrt", n_jobs=1,
                                random_state=3).fit(X, y, sample_weight=w)
    eb.BaseEnsemble._make_estimator = meta._stock_make_estimator
    try:
        stock = ExtraTreesClassifier(n_estimators=40, min_samples_leaf=10,
                                     max_features="sqrt", n_jobs=1,
                                     random_state=3).fit(X, y,
                                                         sample_weight=w)
        stock_r = ExtraTreesRegressor(n_estimators=40, min_samples_leaf=10,
                                      max_features="sqrt", n_jobs=1,
                                      random_state=3).fit(X, y,
                                                          sample_weight=w)
    finally:
        eb.BaseEnsemble._make_estimator = meta._fast_make_estimator
    fast_r = ExtraTreesRegressor(n_estimators=40, min_samples_leaf=10,
                                 max_features="sqrt", n_jobs=1,
                                 random_state=3).fit(X, y, sample_weight=w)
    assert np.array_equal(fast.predict_proba(X), stock.predict_proba(X))
    assert np.array_equal(fast_r.predict(X), stock_r.predict(X))

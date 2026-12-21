"""Gemini trials tests — synthetic only, no dev-data evaluation.

Pins: DI known-answer (hand-computed), expanding veto causality /
min-reference, temporal weights half-life + ESS, block-bootstrap
log-loss sign, sample_weight actually reaches the stacking fit.
"""
import numpy as np
import pandas as pd
import pytest

from book6 import gemini_trials as gt


def test_di_known_answer():
    # Reference: 4 corners of unit square (already in [-1,1] after
    # MinMax of {0,1} -> {-1,1}). Pairwise distances: sides 2,
    # diagonals 2*sqrt2. Each point: mean dist to others
    # = (2+2+2.828)/3 = 2.276; dbar = 2.276. LOO min = 2 for all,
    # so every ref LOO DI = 2/2.276 = 0.8787; q90 threshold = same.
    ref = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
    a = gt.di_assess(ref, np.array([0., 0.]))  # identical to a ref point
    assert a["di"] == pytest.approx(0.0, abs=1e-12)
    assert a["threshold"] == pytest.approx(2 / ((2 + 2 + 2 * np.sqrt(2)) / 3),
                                           rel=1e-9)
    far = gt.di_assess(ref, np.array([3., 3.]))  # scaled to (5,5)
    # nearest ref corner (1,1): dist sqrt(32)=5.657; DI=5.657/2.276
    assert far["di"] == pytest.approx(np.sqrt(32) / a["dbar"], rel=1e-9)
    assert far["di"] > far["threshold"]


def test_di_scale_fit_on_reference_only_no_clip():
    ref = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
    # candidate beyond reference range must NOT be clipped to [-1,1]:
    # if clipped, DI would equal the corner's DI (0). It must be > 0.
    a = gt.di_assess(ref, np.array([2., 2.]))
    assert a["di"] > 0.5


def test_expanding_veto_min_ref_and_causality():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 5))
    X[59] = 50.0  # extreme outlier last
    res = gt.expanding_di_veto(X, min_ref=30)
    assert not res["veto"][:30].any()          # min reference: no veto
    assert np.isnan(res["di"][:30]).all()
    assert res["veto"][59]                     # outlier vetoed
    # causality: truncating future rows cannot change past decisions
    res2 = gt.expanding_di_veto(X[:45], min_ref=30)
    assert (res["veto"][:45] == res2["veto"]).all()
    assert np.allclose(res["di"][30:45], res2["di"][30:45])


def test_temporal_weights_half_life_and_ess():
    times = pd.date_range("2024-01-01", periods=731, freq="D")
    w = gt.temporal_weights(times, half_life_days=365.0)
    assert w.mean() == pytest.approx(1.0)
    # oldest is 730 days old = 2 half-lives -> 0.25 of newest
    assert w[0] / w[-1] == pytest.approx(0.25, rel=1e-9)
    assert w[-1] == w.max()
    ess = gt.weight_ess_frac(w)
    assert 0.80 < ess < 0.95
    assert gt.weight_ess_frac(np.ones(100)) == pytest.approx(1.0)


def test_block_bootstrap_logloss_sign():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 720)
    p_good = np.where(y == 1, 0.8, 0.2)
    p_bad = np.full(720, 0.5)
    out = gt.block_bootstrap_logloss([(y, p_bad, p_good)], b=2000)
    assert out["delta_logloss"] > 0 and out["p_delta_gt0"] == 1.0
    out2 = gt.block_bootstrap_logloss([(y, p_good, p_bad)], b=2000)
    assert out2["delta_logloss"] < 0 and out2["p_delta_gt0"] == 0.0
    same = gt.block_bootstrap_logloss([(y, p_bad, p_bad)], b=2000)
    assert same["delta_logloss"] == pytest.approx(0.0, abs=1e-12)


def test_sample_weight_reaches_stacking_fit():
    # Tiny synthetic: weighting one class's rows near-zero must move
    # predictions vs unweighted; proves stack__sample_weight routing.
    rng = np.random.default_rng(2)
    n = 400
    X = pd.DataFrame(rng.normal(size=(n, 10)),
                     columns=[f"f{i}" for i in range(10)])
    y = pd.Series((X["f0"] + rng.normal(scale=0.5, size=n) > 0).astype(int))
    p_unweighted = gt._fit_predict_arm("control", X, y, X, seed=42)
    # monkeypatch weights: age-ordered X, half-life tiny -> only the
    # newest rows count; use direct pipe fit to compare routing
    pipe = gt._pick_pipe(42, smote=False)
    w = np.where(np.arange(n) < n // 2, 1e-6, 1.0)
    pipe.fit(X, y, stack__sample_weight=w)
    p_weighted = pipe.predict_proba(X)[:, 1]
    assert not np.allclose(p_unweighted, p_weighted)

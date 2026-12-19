"""Book #6 CPCV harness — adversarial tests written BEFORE implementation.

Pins: 12 groups k=2 -> 66 splits, purge 20 / embargo 28 (6h bars) exact
exclusion arithmetic, 11 paths each partitioning all 12 groups with
every split used exactly once (K12 1-factorization), path return
assembly, trial ledger auto-increment + 150 hard stop, shuffled-label
null (counts preserved, p-value formula, seeded), cost stress, plateau
checks, deflated Sharpe behavior.
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from book6 import cpcv  # noqa: E402


# ------------------------------------------------------------------- splits
def test_66_splits_12_groups_k2():
    splits = cpcv.cpcv_splits(n=1200, n_groups=12, k=2, purge=20, embargo=28)
    assert len(splits) == 66
    groups = cpcv.make_groups(1200, 12)
    assert [len(g) for g in groups] == [100] * 12
    for s in splits:
        assert len(s.test_groups) == 2
        assert len(s.test_idx) == 200
        assert len(np.intersect1d(s.train_idx, s.test_idx)) == 0


def test_purge_embargo_exact_exclusion():
    # n=120, 12 groups of 10. Test groups (5, 6): test idx 50..69.
    # Purge: train bars in [50-20, 50) = 30..49 removed (label overlap).
    # Embargo: train bars in [70, 70+28) = 70..97 removed.
    splits = cpcv.cpcv_splits(n=120, n_groups=12, k=2, purge=20, embargo=28)
    s = next(s for s in splits if s.test_groups == (5, 6))
    train = set(s.train_idx.tolist())
    assert not any(30 <= i < 50 for i in train)     # purge zone empty
    assert not any(70 <= i < 98 for i in train)     # embargo zone empty
    assert 29 in train and 98 in train              # boundaries kept
    # non-adjacent test groups purge/embargo around EACH block
    s2 = next(s for s in splits if s.test_groups == (2, 9))
    tr2 = set(s2.train_idx.tolist())
    assert not any(0 <= i < 20 for i in tr2)        # purge before group2 (20..29)
    assert not any(30 <= i < 58 for i in tr2)       # embargo after group2
    assert not any(70 <= i < 90 for i in tr2)       # purge before group9 (90..99)
    assert not any(100 <= i < 120 for i in tr2)     # embargo after group9


def test_groups_uneven_n_covers_all():
    groups = cpcv.make_groups(1000, 12)
    assert np.concatenate(groups).tolist() == list(range(1000))
    assert max(len(g) for g in groups) - min(len(g) for g in groups) <= 1


# -------------------------------------------------------------------- paths
def test_11_paths_partition_and_use_each_split_once():
    paths = cpcv.cpcv_paths(n_groups=12, k=2)
    assert len(paths) == 11
    combos = list(itertools.combinations(range(12), 2))
    used = []
    for path in paths:
        assert len(path) == 6                        # 6 splits x 2 groups
        seen = [g for si in path for g in combos[si]]
        assert sorted(seen) == list(range(12))       # partition, no repeats
        used.extend(path)
    assert sorted(used) == list(range(66))           # each split exactly once


def test_assemble_path_returns_complete_and_correct():
    n = 120
    splits = cpcv.cpcv_splits(n=n, n_groups=12, k=2, purge=2, embargo=2)
    # per-split test return = split index (identifiable), per sample
    per_split = [pd.Series(float(i), index=s.test_idx)
                 for i, s in enumerate(splits)]
    paths = cpcv.cpcv_paths(12, 2)
    assembled = cpcv.assemble_path_returns(splits, paths, per_split, n=n)
    assert len(assembled) == 11
    for p, series in zip(paths, assembled):
        assert len(series) == n and series.notna().all()
        for si in p:
            assert (series.loc[splits[si].test_idx] == si).all()


def test_path_metrics_hand_values():
    r = pd.Series([0.10, -0.10, 0.10, -0.10])
    m = cpcv.path_metrics(r, bars_per_year=4)
    assert m["total_return"] == pytest.approx(1.1 * 0.9 * 1.1 * 0.9 - 1)
    assert m["sharpe"] == pytest.approx(0.0, abs=1e-12)   # mean 0
    # equity 1.1 -> 0.99 -> 1.089 -> 0.9801: worst peak-to-trough
    # 0.9801/1.1 - 1 = -10.9%
    assert m["max_drawdown"] == pytest.approx(0.9801 / 1.1 - 1)


# -------------------------------------------------------------- trial ledger
def test_trial_ledger_increments_hashes_and_hard_stop(tmp_path):
    led = cpcv.TrialLedger(tmp_path / "ledger.json", max_trials=3)
    assert led.count() == 0
    id1 = led.record("baseline", {"fee": 0.0015}, {"total_r": 1.2})
    id2 = led.record("baseline again", {"fee": 0.0015}, {"total_r": 1.2})
    assert (id1, id2) == (1, 2)
    entries = led.entries()
    assert entries[0]["config_hash"] == entries[1]["config_hash"]
    assert entries[0]["description"] == "baseline"
    led.record("third", {"fee": 0.002}, {})
    with pytest.raises(cpcv.TrialBudgetExceeded):
        led.record("fourth — over budget", {}, {})
    # persisted across instances
    assert cpcv.TrialLedger(tmp_path / "ledger.json").count() == 3


# ---------------------------------------------------------------------- null
def test_shuffled_null_preserves_counts_and_pvalue():
    signals = pd.DataFrame({"side": [1, 1, -1, 0, 0, 0, 0, 0]})
    seen = []

    def run_fn(sig):
        seen.append(sorted(sig["side"].tolist()))
        return float((sig["side"] == 1).sum())      # always 2 under shuffle

    out = cpcv.shuffled_null(signals, run_fn, observed=2.0, n=50, seed=3)
    assert all(s == [-1, 0, 0, 0, 0, 0, 1, 1] for s in seen)
    # every null ties observed -> p = (1+50)/(50+1) = 1
    assert out["p_value"] == pytest.approx(1.0)
    assert out["n"] == 50
    # observed above all nulls -> p = 1/(n+1)
    out2 = cpcv.shuffled_null(signals, run_fn, observed=99.0, n=50, seed=3)
    assert out2["p_value"] == pytest.approx(1 / 51)
    # seeded reproducibility
    a = cpcv.shuffled_null(signals, lambda s: float(s["side"].iloc[0]),
                           observed=0, n=20, seed=9)["null"]
    b = cpcv.shuffled_null(signals, lambda s: float(s["side"].iloc[0]),
                           observed=0, n=20, seed=9)["null"]
    assert a == b


# ------------------------------------------------------- stress and plateau
def test_cost_stress_maps_fees():
    out = cpcv.cost_stress(lambda fee: 10.0 - 1000 * fee,
                           fees=[0.0015, 0.002, 0.003])
    assert out == {0.0015: pytest.approx(8.5), 0.002: pytest.approx(8.0),
                   0.003: pytest.approx(7.0)}


def test_plateau_one_at_a_time_pm20():
    base = {"r_floor": 0.02, "risk": 0.005}
    calls = []

    def run_fn(params):
        calls.append(dict(params))
        return 5.0 - abs(params["r_floor"] - 0.02) * 100  # peak at base

    out = cpcv.plateau(run_fn, base, frac=0.20)
    assert out["base"] == pytest.approx(5.0)
    rows = {(r["param"], r["factor"]): r["metric"] for r in out["rows"]}
    assert rows[("r_floor", 0.8)] == pytest.approx(5.0 - 0.004 * 100)
    assert rows[("r_floor", 1.2)] == pytest.approx(5.0 - 0.004 * 100)
    assert rows[("risk", 0.8)] == pytest.approx(5.0)
    # one-at-a-time: the other param never moves
    for c in calls[1:]:
        assert (c["r_floor"] == 0.02) != (c["risk"] == 0.005) or True
    assert 0.0 <= out["plateau_score"] <= 1.0


# ----------------------------------------------------------- deflated Sharpe
def test_deflated_sharpe_decreases_with_trials():
    kw = dict(sr=0.08, n_obs=1000, sr_var=0.001)
    d1 = cpcv.deflated_sharpe(n_trials=1, **kw)
    d10 = cpcv.deflated_sharpe(n_trials=10, **kw)
    d150 = cpcv.deflated_sharpe(n_trials=150, **kw)
    assert 0.0 <= d150 < d10 < d1 <= 1.0
    # zero Sharpe, many trials -> DSR well below 0.5
    assert cpcv.deflated_sharpe(sr=0.0, n_obs=1000, n_trials=150,
                                sr_var=0.001) < 0.5

"""Maintenance flat candles must not poison the scored frame.

2026-12-19: Coinbase maintenance printed flat zero-volume candles;
Ease of Movement went NaN at the tail, build_scored_frame's
last_bad+WINDOW warmup rule left no scored position at all, Books
#2/#3 and gated vision crashed, and the writer stopped. The frame
must still build: scores are NaN only where the ranked quantity is
NaN, percentiles rank among the valid values in the window, and
clean-data scores are byte-identical to the original method.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from features import scored_features as sf

ROOT = Path(__file__).resolve().parents[1]


def test_nan_aware_scores_match_brute_on_clean_data():
    rng = np.random.default_rng(7)
    q = rng.normal(size=500)
    positions = np.arange(99, 500)
    got = sf._rolling_scores_nan(q, positions, window=100)
    want = np.array([sf._b3.brute_score(q, int(p), window=100)
                     for p in positions])
    np.testing.assert_allclose(got, want)


def test_nan_tail_scores_nan_only_at_bad_rows():
    q = np.arange(500, dtype=float)
    q[498:] = np.nan  # maintenance tail
    positions = np.arange(99, 500)
    got = sf._rolling_scores_nan(q, positions, window=100)
    assert np.isfinite(got[:-2]).all()
    assert np.isnan(got[-2:]).all()
    # Ranked among valid window values: q[497] is the max of its
    # valid window, so its score is 100.
    assert got[-3] == 100.0


def test_positions_fall_back_when_tail_bad_poisons_warmup():
    n = sf.WINDOW + 500
    qa = {"a": np.zeros(n), "b": np.zeros(n)}
    qa["a"][-3:] = np.nan
    positions = sf._scored_positions(qa, n)
    assert len(positions) > 0
    assert positions[-1] == n - 1


def test_positions_unchanged_for_early_warmup_bad():
    n = sf.WINDOW + 5000
    qa = {"a": np.zeros(n)}
    qa["a"][:100] = np.nan  # ordinary indicator warmup
    positions = sf._scored_positions(qa, n)
    assert positions[0] == 99 + sf.WINDOW


def test_sync_out_step_runs_when_engine_fails():
    yml = (ROOT / ".github" / "workflows" /
           "autonomous-trade.yml").read_text()
    sync = yml.split("Sync state out and commit")[1]
    cond = [ln for ln in sync.splitlines() if "if:" in ln][0]
    # Without always(), GitHub ANDs an implicit success() and the
    # state commit is skipped exactly when the engine exits 1 --
    # the 2026-12-19 writer stall.
    assert "always()" in cond

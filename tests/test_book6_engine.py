"""Stage 5: Book #6 engine — shadow/paper, isolated, hash-pinned seat.

G1 FAILED at stage 4, so the default mode is shadow-observe: decisions
are recorded, NO fills are taken, equity stays at the $100k flat seed
until Kass rules. Paper fills exist behind an explicit mode flip and
the seat gate; a missing meta model means q is blank (never faked)
and A+meta entries are blocked, loudly recorded.
"""
import json

import numpy as np
import pandas as pd
import pytest

from book6 import engine as eng


def make_bars(n=24 * 220, start="2025-01-01", trend=0.0006, seed=7):
    """Synthetic hourly bars with a steady uptrend so the A rule fires."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n, freq="h")
    rets = trend + rng.normal(0, 0.002, n)
    close = 100_000 * np.exp(np.cumsum(rets))
    open_ = np.concatenate([[close[0]], close[:-1]])
    hi = np.maximum(open_, close) * 1.001
    lo = np.minimum(open_, close) * 0.999
    return pd.DataFrame(
        {"open": open_, "high": hi, "low": lo, "close": close,
         "volume": np.full(n, 100.0), "is_gap": False}, index=idx)


def seat_dict(**over):
    s = eng.default_seat()
    s.update(over)
    s["seat_hash"] = eng.seat_hash(s)
    return s


def make_engine(tmp_path, seat=None, scorer=None):
    seat = seat or seat_dict()
    seat_path = tmp_path / "seat.json"
    seat_path.write_text(json.dumps(seat))
    return eng.Book6Engine(
        db_path=tmp_path / "paper_book6.db",
        state_path=tmp_path / "book6_state.json",
        seat_path=seat_path, scorer=scorer)


def seeded(tmp_path, seat=None, scorer=None, bars=None):
    bars = bars if bars is not None else make_bars()
    anchor = bars.index[-24 * 10]          # last 10 days are live window
    anchor = anchor.floor("6h")
    e = make_engine(tmp_path, seat, scorer)
    e.seed(bars[bars.index < anchor], anchor=anchor)
    return e, bars, anchor


def test_default_seat_is_a_plus_meta_shadow_g1_failed():
    s = eng.default_seat()
    assert s["variant"] == "A+meta"          # as designed, NOT long-only
    assert s["mode"] == "shadow"
    assert s["initial_equity"] == 100_000.0
    assert s["meta"]["model_file"] is None   # none persisted at stage 4
    assert s["g1"]["verdict"] == "FAILED"
    assert s["g1"]["dsr_approx"] == pytest.approx(0.74)
    assert s["g1"]["dsr_gate"] == 0.95
    assert s["g1"]["null_p"] == pytest.approx(0.267)
    assert s["g1"]["auc"] == pytest.approx(0.467)
    assert "crown" in s["seat_policy"]["policy"]
    assert eng.seat_hash(s) == s["seat_hash"]


def test_shadow_records_decisions_but_takes_no_fills(tmp_path):
    e, bars, anchor = seeded(tmp_path)
    out = e.step_many(bars[bars.index >= anchor])
    assert out["mode"] == "shadow"
    assert out["equity"] == 100_000.0        # flat seed, untouched
    assert out["position"] is None
    assert out["n_fills"] == 0 and out["n_trades"] == 0
    dec = e.decisions()
    assert len(dec) > 0                      # 6h clock decisions recorded
    assert all(d["verdict"] != "filled" for d in dec)
    # no meta model seated -> q blank, never invented
    assert all(d["q"] is None for d in dec)
    state = json.loads((tmp_path / "book6_state.json").read_text())
    assert state["equity"] == 100_000.0 and state["mode"] == "shadow"


def test_step_is_idempotent_and_conflict_is_loud(tmp_path):
    e, bars, anchor = seeded(tmp_path)
    live = bars[bars.index >= anchor]
    first = e.step_many(live)
    again = e.step_many(live)                # exact replay: no-op
    assert again["equity"] == first["equity"]
    assert again["n_decisions"] == first["n_decisions"]
    assert again["last_processed"] == first["last_processed"]
    bad = live.copy()
    bad.iloc[0, bad.columns.get_loc("close")] *= 1.05
    with pytest.raises(eng.BarConflict):
        e.step_many(bad.iloc[:1])


def test_small_exchange_revision_keeps_stored_bar_and_records(tmp_path):
    # 2026-12-29: Coinbase restated a closed candle (close -0.001%,
    # volume +0.9%) after Book #6 stored it; raising froze the book ~20h.
    e, bars, anchor = seeded(tmp_path)
    live = bars[bars.index >= anchor]
    first = e.step_many(live)
    revised = live.copy()
    revised.iloc[0, revised.columns.get_loc("close")] *= 0.99999
    revised.iloc[0, revised.columns.get_loc("volume")] *= 1.009
    out = e.step_many(revised)          # must not raise
    assert out["equity"] == first["equity"]   # stored bar kept
    assert out["bar_revisions"] == 1
    revs = e.bar_revisions()
    assert len(revs) == 1 and revs[0]["stored"] != revs[0]["revised"]
    e.step_many(revised)                # deduped, not re-recorded
    assert len(e.bar_revisions()) == 1


def test_seat_hash_tamper_fails_loudly(tmp_path):
    e, bars, anchor = seeded(tmp_path)
    seat = json.loads((tmp_path / "seat.json").read_text())
    seat["variant"] = "A+meta-longonly"      # silent variant swap
    (tmp_path / "seat.json").write_text(json.dumps(seat))
    with pytest.raises(eng.SeatHashMismatch):
        eng.Book6Engine(db_path=tmp_path / "paper_book6.db",
                        state_path=tmp_path / "book6_state.json",
                        seat_path=tmp_path / "seat.json")


def test_paper_mode_without_meta_model_blocks_entries(tmp_path):
    e, bars, anchor = seeded(tmp_path, seat=seat_dict(mode="paper"))
    out = e.step_many(bars[bars.index >= anchor])
    assert out["n_fills"] == 0               # A+meta needs a seated gate
    cand = [d for d in e.decisions() if d["side"] != 0]
    if cand:                                 # uptrend should candidate
        assert all(d["reason"] == "no_seat_model" for d in cand)


def test_paper_mode_with_scorer_fills_only_through_q_gate(tmp_path):
    calls = []

    def scorer(row):                          # q above any sane threshold
        calls.append(row)
        return 0.99

    seat = seat_dict(mode="paper")
    seat["meta"] = {**seat["meta"], "model_file": "injected-test-scorer",
                    "threshold": 0.60}
    seat["seat_hash"] = eng.seat_hash(seat)
    e, bars, anchor = seeded(tmp_path, seat=seat, scorer=scorer)
    out = e.step_many(bars[bars.index >= anchor])
    cand = [d for d in e.decisions() if d["side"] != 0]
    assert cand, "synthetic uptrend must produce A candidates"
    assert all(d["q"] == pytest.approx(0.99) for d in cand)
    assert out["n_fills"] >= 1               # gate passed -> paper fill
    # hourly stops ran: equity marked, position or closed trade exists
    assert out["position"] is not None or out["n_trades"] >= 1


def test_q_below_threshold_vetoes(tmp_path):
    seat = seat_dict(mode="paper")
    seat["meta"] = {**seat["meta"], "model_file": "injected-test-scorer",
                    "threshold": 0.60}
    seat["seat_hash"] = eng.seat_hash(seat)
    e, bars, anchor = seeded(tmp_path, seat=seat, scorer=lambda r: 0.10)
    out = e.step_many(bars[bars.index >= anchor])
    assert out["n_fills"] == 0
    cand = [d for d in e.decisions() if d["side"] != 0]
    assert cand and all(d["reason"] == "q_veto" for d in cand)


def test_longonly_variant_is_parameterizable_not_default(tmp_path):
    seat = seat_dict(mode="paper", variant="A-longonly")
    e, bars, anchor = seeded(tmp_path, seat=seat)
    out = e.step_many(bars[bars.index >= anchor])
    assert all(d["side"] >= 0 or d["reason"] == "shorts_off"
               for d in e.decisions())
    assert out["variant"] == "A-longonly"


def test_isolation_paths_are_book6_own():
    assert eng.DEFAULT_DB.name == "paper_book6.db"
    assert eng.DEFAULT_STATE.name == "book6_state.json"
    assert eng.DEFAULT_SEAT.parent.name == "book6_seat"

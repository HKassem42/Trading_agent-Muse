"""Test clocks (Kass, 2026-12-11): the Master desk's 24-hour decision
clock for the Training Lab -- what each brain did on its grading exam,
hour by Detroit hour. The grader records per-window clocks in
evaluate_ppo, _agg sums them over the whole exam into the registry,
and compact.build_training_testclocks publishes a bounded feed
(champion + newest challengers). Models graded before the recording
existed read NA -- never a reconstructed split.

Run: .venv/bin/python -m pytest tests/test_test_clocks.py -q
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from training.nightly import (  # noqa: E402
    _agg, _clock_action, _detroit_hour, _sum_test_clocks,
)
from src.dashboards import compact  # noqa: E402


def _clock(total_hold=24):
    hours = [[1, 0, 0, 0, 0] for _ in range(24)]
    return {"from": "2026-12-01T00:00:00+00:00",
            "to": "2026-12-10T23:00:00+00:00",
            "total": total_hold, "hours": hours}


def test_clock_action_names_covers_like_master():
    # Buy while short = cover; buy flat/long = buy.
    assert _clock_action(1, -0.5, False) == "cover"
    assert _clock_action(1, 0.0, False) == "buy"
    assert _clock_action(1, 0.5, False) == "buy"
    # Production sell while short is a dead button, named sell;
    # Kass's sell-closes-both sell while short closes = cover.
    assert _clock_action(2, -0.5, False) == "sell"
    assert _clock_action(2, -0.5, True) == "cover"
    assert _clock_action(2, 0.5, True) == "sell"
    assert _clock_action(0, -0.5, True) == "hold"
    assert _clock_action(3, 0.0, False) == "short"


def test_detroit_hour_handles_dst_and_naive_utc():
    # Winter EST (UTC-5): 05:00 UTC = midnight Detroit.
    assert _detroit_hour("2026-01-15T05:00:00+00:00") == 0
    # Summer EDT (UTC-4): 04:00 UTC = midnight Detroit.
    assert _detroit_hour("2026-06-15T04:00:00+00:00") == 0
    # Naive stamps are UTC by feed convention.
    assert _detroit_hour("2026-06-15T16:00:00") == 12


def test_sum_test_clocks_sums_all_windows():
    out = _sum_test_clocks([_clock(), _clock(), _clock()])
    assert out["total"] == 72
    assert out["hours"][0] == [3, 0, 0, 0, 0]
    assert out["from"] == "2026-12-01T00:00:00+00:00"


def test_sum_test_clocks_refuses_partial():
    assert _sum_test_clocks([_clock(), None]) is None
    assert _sum_test_clocks([]) is None
    bad = _clock()
    bad["hours"] = bad["hours"][:23]
    assert _sum_test_clocks([bad]) is None


def _window(clock):
    return {"score": 1.0, "total_pnl": 2.0, "bench_pnl": 0.0,
            "max_drawdown": 1.0, "mean_drawdown": 1.0,
            "mean_reward": 0.0, "round_trips_per_day": 1.0,
            "episodes": 10,
            "action_mix": {"hold": 1.0, "buy": 0.0,
                           "sell": 0.0, "short": 0.0},
            "test_clock": clock}


def test_agg_records_summed_test_clock():
    res = {"windows": [_window(_clock()) for _ in range(3)],
           "agg_score": 1.0, "total_pnl": 6.0, "mean_reward": 0.0}
    out = _agg(res)
    assert out["test_clock"]["total"] == 72
    # Pre-recording windows (no clock key) aggregate to None, not a
    # fabricated partial clock.
    legacy = _window(None)
    del legacy["test_clock"]
    res2 = {"windows": [legacy for _ in range(3)],
            "agg_score": 1.0, "total_pnl": 6.0, "mean_reward": 0.0}
    assert _agg(res2)["test_clock"] is None
    assert _agg(None)["test_clock"] is None


def _run(rid, kind="ppo", clock=None, champ_clock=None, promoted=False):
    metrics = {"challenger": {"score": 1.0, "action_mix": {
        "hold": 0.5, "buy": 0.1, "sell": 0.2, "short": 0.2}}}
    if clock is not None:
        metrics["challenger"]["test_clock"] = clock
    if champ_clock is not None:
        metrics["champion"] = {"test_clock": champ_clock}
    return {"id": rid, "ts": "2026-12-11T05:00:00+00:00", "kind": kind,
            "metrics": metrics, "promoted": promoted}


def test_feed_builder_bounds_and_na(monkeypatch):
    runs = [_run(200 - i) for i in range(12)]
    runs.append(_run(153, promoted=True))
    monkeypatch.setattr(compact, "build_champions", lambda rd=None: {
        "ppo": [[1, 153, "PPO champ", 100.0, 200.0, 1]]})
    monkeypatch.setattr(compact, "_models_index",
                        lambda rd: [[r["id"], "12-11", f"Run {r['id']}",
                                     0, 0, 1.0, 0, None, None]
                                    for r in rd])
    out = compact.build_training_testclocks(runs)
    assert out["tz"] == "America/Detroit"
    assert out["actions"] == ["hold", "buy", "sell", "short", "cover"]
    assert len(out["clocks"]) == compact.TEST_CLOCK_MAX
    champ = out["clocks"][0]
    assert champ["run"] == 153 and champ["role"] == "champion"
    # No recorded clock anywhere -> honest NA with the recorded mix.
    assert champ["hours"] is None and champ["total"] is None
    assert "weren't recorded" in champ["na"]
    assert champ["mix"]["buy"] == 0.1
    assert [c["run"] for c in out["clocks"][1:]] == \
        [200, 199, 198, 197, 196, 195, 194, 193, 192, 191, 190]


def test_feed_builder_serves_recorded_and_regraded_clocks(monkeypatch):
    clock = _clock()
    # Champion 153 has no crowning clock; run 200's duel re-graded it
    # with one. Challenger 200 has its own.
    runs = [_run(200, clock=clock, champ_clock=clock),
            _run(153, promoted=True)]
    monkeypatch.setattr(compact, "build_champions", lambda rd=None: {
        "ppo": [[1, 153, "PPO champ", 100.0, 200.0, 1]]})
    monkeypatch.setattr(compact, "_models_index",
                        lambda rd: [[r["id"], "12-11", f"Run {r['id']}",
                                     0, 0, 1.0, 0, None, None]
                                    for r in rd])
    out = compact.build_training_testclocks(runs)
    champ, chall = out["clocks"]
    assert champ["total"] == 24 and champ["source_run"] == 200
    assert "re-graded in run 200" in champ["exam"]
    assert chall["total"] == 24 and chall["source_run"] == 200
    assert chall["exam"] == "grading exam"


def test_feed_builder_drops_misfooted_clock(monkeypatch):
    bad = _clock()
    bad["total"] = 999  # hours sum to 24
    runs = [_run(200, clock=bad)]
    monkeypatch.setattr(compact, "build_champions", lambda rd=None: None)
    monkeypatch.setattr(compact, "_models_index",
                        lambda rd: [[200, "12-11", "Run 200", 0, 0,
                                     1.0, 0, None, None]])
    out = compact.build_training_testclocks(runs)
    assert out["clocks"][0]["hours"] is None

"""Feed-extension evidence tests (Claude round 3, Kass approved
2026-12-17; safer route 2026-12-18: production exports the data,
no local model loading).

Paired counts / bin ledger / failed_stage are grading-adjacent math:
hand-computed reference values, adversarial shapes (ties, empty bins,
boundary votes, malformed registry rows), and the evidence feed's
structural caps + blank-not-fake nulls.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from training import nightly  # noqa: E402
from src.dashboards import compact  # noqa: E402


# -- paired counts ---------------------------------------------------

def test_paired_counts_hand_computed():
    # y:        1 1 0 0 1 0 1 0
    # chall:    1 0 0 1 1 0 0 0   right on 0,2,4,5,7
    # champ:    1 1 1 0 0 0 1 1   right on 0,1,3,5,6
    # b = only challenger right: idx 2,4,7 -> 3
    # c = only champion right:   idx 1,3,6 -> 3
    y =     [1, 1, 0, 0, 1, 0, 1, 0]
    chall = [1, 0, 0, 1, 1, 0, 0, 0]
    champ = [1, 1, 1, 0, 0, 0, 1, 1]
    out = nightly.paired_counts(chall, champ, y)
    assert out == {"b": 3, "c": 3, "n": 8, "margin": 0.0}
    # margin identity: (b-c)/n == chall_acc - champ_acc
    assert out["margin"] == pytest.approx(
        np.mean(np.array(chall) == y) - np.mean(np.array(champ) == y))


def test_paired_counts_margin_sign_and_value():
    y = [1] * 10
    chall = [1] * 7 + [0] * 3
    champ = [1] * 5 + [0] * 5
    out = nightly.paired_counts(chall, champ, y)
    assert (out["b"], out["c"], out["n"]) == (2, 0, 10)
    assert out["margin"] == pytest.approx(0.2)


def test_paired_counts_rejects_mismatch_and_empty():
    with pytest.raises(ValueError):
        nightly.paired_counts([1, 0], [1], [1, 0])
    with pytest.raises(ValueError):
        nightly.paired_counts([], [], [])


# -- bin ledger ------------------------------------------------------

def test_bin_ledger_hand_computed():
    # 10 bins over [0,1]; call = up iff vote >= 0.5
    votes = [0.05, 0.15, 0.55, 0.55, 0.95, 0.45, 0.50, 1.00, 0.00]
    y =     [0,    1,    1,    0,    1,    0,    1,    1,    0]
    bins = nightly.bin_ledger(votes, y)
    assert len(bins) == 10
    # bin0 [0,.1): votes .05(y0,call0 ok), .00(y0 ok) -> n2 corr2 up0
    assert bins[0] == [2, 2, 0]
    # bin1 [.1,.2): .15 y1 call0 wrong -> n1 corr0 up1
    assert bins[1] == [1, 0, 1]
    # bin4 [.4,.5): .45 y0 call0 ok -> n1 corr1 up0
    assert bins[4] == [1, 1, 0]
    # bin5 [.5,.6): .55 y1 ok, .55 y0 wrong, .50 y1 ok -> n3 corr2 up2
    assert bins[5] == [3, 2, 2]
    # bin9 [.9,1]: .95 y1 ok, 1.00 y1 ok -> n2 corr2 up2
    assert bins[9] == [2, 2, 2]
    assert sum(b[0] for b in bins) == len(votes)
    assert sum(b[2] for b in bins) == sum(y)


def test_bin_ledger_rejects_bad_input():
    with pytest.raises(ValueError):
        nightly.bin_ledger([], [])
    with pytest.raises(ValueError):
        nightly.bin_ledger([0.5], [1, 0])
    with pytest.raises(ValueError):
        nightly.bin_ledger([1.5], [1])


# -- failed_stage ----------------------------------------------------

def test_failed_stage_stacker_and_ppo():
    assert nightly.stacker_failed_stage(False) == "exam"
    assert nightly.stacker_failed_stage(True) is None
    assert nightly.ppo_failed_stage(False, None) == "windows"
    assert nightly.ppo_failed_stage(True, "floor: P&L $0 ≤ $0") == "floor"
    assert nightly.ppo_failed_stage(True, None) is None


# -- stacker metrics carry evidence, guarded -------------------------

def test_stacker_metrics_evidence_passthrough_and_guard():
    ev = {"paired": {"b": 1, "c": 2, "n": 3, "margin": -0.3333}}
    m = nightly.stacker_run_metrics(0.5, 0.51, 0.5, 0.5, 5, False,
                                    "reason", evidence=ev,
                                    failed_stage="exam")
    assert m["evidence"] == ev
    assert m["failed_stage"] == "exam"
    # no evidence -> keys absent/null, never fabricated
    m2 = nightly.stacker_run_metrics(0.5, 0.51, 0.5, 0.5, 5, False, "r")
    assert "evidence" not in m2
    assert m2["failed_stage"] is None


# -- champion vote export --------------------------------------------

class _FakeModel:
    def predict_proba(self, X):
        p = np.linspace(0.4, 0.6, len(X))
        return np.column_stack([1 - p, p])


def _sup(n=10, start="2026-11-23 06:00"):
    idx = pd.date_range(start, periods=n, freq="h", tz="UTC")
    return pd.DataFrame({"target": [i % 2 for i in range(n)]}, index=idx)


def test_export_champion_votes_since_crowning(tmp_path, monkeypatch):
    monkeypatch.setattr(nightly, "champion_holdout_frame",
                        lambda df, hold, meta: (hold[["target"]], "ha10"))
    out = tmp_path / "champion_votes.json"
    meta = {"run_id": 152, "crowned_at": "2026-11-23T05:30:27+00:00",
            "feature_set": "ha10"}
    summary = nightly.export_champion_votes(
        None, _sup(10), meta, _FakeModel(), out, sha="abc123")
    payload = json.loads(out.read_text())
    assert payload["run"] == 152
    assert payload["sha"] == "abc123"
    assert len(payload["rows"]) == 10
    epoch, p_up, y = payload["rows"][0]
    assert epoch == int(pd.Timestamp("2026-11-23 06:00", tz="UTC").timestamp())
    assert 0.0 <= p_up <= 1.0 and y in (0, 1)
    assert summary["n"] == 10


def test_export_champion_votes_excludes_precrown_and_caps(tmp_path,
                                                           monkeypatch):
    monkeypatch.setattr(nightly, "champion_holdout_frame",
                        lambda df, hold, meta: (hold[["target"]], "ha10"))
    out = tmp_path / "champion_votes.json"
    meta = {"run_id": 152, "crowned_at": "2026-11-23T05:30:27+00:00"}
    sup = _sup(20, start="2026-11-23 00:00")  # 6 rows pre-crown
    nightly.export_champion_votes(None, sup, meta, _FakeModel(), out,
                                  sha="x", cap=5)
    rows = json.loads(out.read_text())["rows"]
    assert len(rows) == 5  # newest 5 of the 14 post-crown rows
    assert rows[0][0] == int(
        pd.Timestamp("2026-11-23 15:00", tz="UTC").timestamp())


def test_export_champion_votes_naive_index_production_shape(
        tmp_path, monkeypatch):
    # Production fetch_klines index is tz-NAIVE UTC (tz_localize(None)
    # in both adapters); crowned_at is tz-aware. 2026-12-20 failure:
    # comparing them raised TypeError every retrain, guarded silent.
    monkeypatch.setattr(nightly, "champion_holdout_frame",
                        lambda df, hold, meta: (hold[["target"]], "ha10"))
    idx = pd.date_range("2026-11-23 00:00", periods=20, freq="h")
    sup = pd.DataFrame({"target": [i % 2 for i in range(20)]}, index=idx)
    out = tmp_path / "champion_votes.json"
    meta = {"run_id": 152, "crowned_at": "2026-11-23T05:30:27+00:00"}
    summary = nightly.export_champion_votes(
        None, sup, meta, _FakeModel(), out, sha="x")
    rows = json.loads(out.read_text())["rows"]
    assert summary["n"] == 14  # 06:00..19:00, pre-crown excluded
    assert rows[0][0] == int(
        pd.Timestamp("2026-11-23 06:00", tz="UTC").timestamp())


def test_export_champion_votes_drops_nan_inf_rows_counted(
        tmp_path, monkeypatch):
    def frame(df, hold, meta):
        X = hold[["target"]].astype(float).copy()
        X.iloc[2, 0] = np.nan
        X.iloc[5, 0] = np.inf
        return X, "ha10"
    monkeypatch.setattr(nightly, "champion_holdout_frame", frame)
    out = tmp_path / "champion_votes.json"
    meta = {"run_id": 152, "crowned_at": "2026-11-23T05:30:27+00:00"}
    summary = nightly.export_champion_votes(
        None, _sup(10), meta, _FakeModel(), out, sha="x")
    payload = json.loads(out.read_text())
    assert summary["n"] == 8
    assert summary["dropped"] == 2
    assert payload["dropped"] == 2
    epochs = [r[0] for r in payload["rows"]]
    base = int(pd.Timestamp("2026-11-23 06:00", tz="UTC").timestamp())
    assert base + 2 * 3600 not in epochs
    assert base + 5 * 3600 not in epochs


def test_vote_export_status_records_failure_reason(tmp_path):
    path = tmp_path / "champion_votes_status.json"
    nightly.write_vote_export_status(
        path, ok=False, run=152,
        error="TypeError: Invalid comparison")
    status = json.loads(path.read_text())
    assert status["ok"] is False
    assert status["run"] == 152
    assert "TypeError" in status["error"]
    assert status["at"]
    nightly.write_vote_export_status(path, ok=True, run=152, n=600,
                                     dropped=2)
    status = json.loads(path.read_text())
    assert status["ok"] is True and status["n"] == 600
    assert status["dropped"] == 2 and status["error"] is None


def test_export_champion_votes_no_crown_date_no_file(tmp_path):
    out = tmp_path / "champion_votes.json"
    summary = nightly.export_champion_votes(
        None, _sup(5), {"run_id": 152}, _FakeModel(), out, sha="x")
    assert summary is None
    assert not out.exists()


# -- evidence feed builder -------------------------------------------

def _run(rid, kind, metrics, ts="2026-12-18T05:00:00+00:00"):
    return {"id": rid, "ts": ts, "kind": kind, "promoted": 0,
            "metrics": metrics}


def _evidence_metrics(b=10, c=8):
    return {
        "challenger_acc": 0.52, "champion_acc": 0.51,
        "failed_stage": "exam",
        "evidence": {
            "paired": {"b": b, "c": c, "n": 792,
                       "margin": round((b - c) / 792, 4)},
            "bins_chall": [[79, 40, 39]] * 10,
            "bins_champ": [[79, 39, 39]] * 10,
            "champ_rescore": {"run": 152, "acc": 0.5101, "n": 792,
                              "from": "2026-11-15T06:00:00+00:00",
                              "to": "2026-12-18T05:00:00+00:00"},
            "exam": {"from": "2026-11-15T06:00:00+00:00",
                     "to": "2026-12-18T05:00:00+00:00",
                     "n": 792, "up_share": 0.47},
        },
    }


def test_evidence_feed_shape_caps_and_nulls(tmp_path, monkeypatch):
    runs = [_run(1000 - i, "stacker", _evidence_metrics())
            for i in range(30)]
    runs += [_run(2000 - i, "ppo", {"failed_stage": "windows"})
             for i in range(5)]
    runs.append(_run(1, "stacker", {"challenger_acc": 0.5}))  # legacy
    monkeypatch.setattr(compact, "ROOT", tmp_path)
    feed = compact.build_training_evidence(runs)
    assert len(feed["duels"]) == compact.EVIDENCE_DUEL_CAP
    assert len(feed["rescore"]) <= compact.EVIDENCE_RESCORE_CAP
    d = feed["duels"][0]
    assert d["paired"] == {"b": 10, "c": 8, "n": 792, "margin": 0.0025}
    assert d["failed_stage"] == "exam"
    assert feed["funnel"]["stacker"]["exam"] == 30
    assert feed["funnel"]["stacker"]["unclassified"] == 1
    assert feed["funnel"]["ppo"]["windows"] == 5
    # no votes file -> null, never fabricated; swept missing -> null
    assert feed["champ_votes"] is None
    assert feed["swept"] is None


def test_evidence_feed_votes_validated_and_capped(tmp_path, monkeypatch):
    monkeypatch.setattr(compact, "ROOT", tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "stacker_champion.json").write_text(
        json.dumps({"run_id": 152}))
    rows = [[1700000000 + 3600 * i, 0.51, i % 2] for i in range(7000)]
    (tmp_path / "data" / "champion_votes.json").write_text(json.dumps(
        {"run": 152, "sha": "abc", "crowned_at": "2026-11-23T05:30:27+00:00",
         "rows": rows}))
    feed = compact.build_training_evidence([])
    cv = feed["champ_votes"]
    assert cv["run"] == 152
    assert len(cv["rows"]) == compact.CHAMP_VOTES_CAP
    assert cv["rows"][-1] == rows[-1]
    # stale champion identity -> null, not another champion's votes
    (tmp_path / "models" / "stacker_champion.json").write_text(
        json.dumps({"run_id": 999}))
    assert compact.build_training_evidence([])["champ_votes"] is None


def test_evidence_feed_drops_malformed_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(compact, "ROOT", tmp_path)
    bad = _evidence_metrics()
    bad["evidence"]["paired"] = {"b": "x", "c": 1, "n": 792}
    runs = [_run(5, "stacker", bad)]
    feed = compact.build_training_evidence(runs)
    assert feed["duels"] == [] or feed["duels"][0]["paired"] is None


def test_evidence_feed_survives_non_dict_metrics(tmp_path, monkeypatch):
    monkeypatch.setattr(compact, "ROOT", tmp_path)
    runs = [_run(1, "stacker", "double-encoded"),
            _run(2, "ppo", ["x"]),
            _run(3, "stacker", 5)]
    feed = compact.build_training_evidence(runs)
    assert feed["duels"] == []
    assert feed["funnel"]["stacker"]["unclassified"] == 2
    assert feed["funnel"]["ppo"]["unclassified"] == 1

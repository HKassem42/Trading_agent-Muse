"""Blank-not-fake audit pins (2026-11-24): a missing/unknown value in a
dashboard feed must render as null, never as a fabricated default --
no default run number, driver, eyes, champion, threshold, 0.0 stat,
or 0.00% delta for a value that was never measured. Keys stay present
so the feed shape is stable; only the value goes null."""

import json
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dashboards import compact, snapshot  # noqa: E402


# ---------------------------------------------------------------
# Desk identity blocks: an empty manifest names nothing.
# ---------------------------------------------------------------

def test_shadow_desk_block_empty_manifest_is_null_not_run64():
    d = compact._shadow_desk_block({})
    assert d["driver"] == {"brain": None, "run": None, "label": None}
    assert d["eyes"]["run"] is None and d["eyes"]["champion"] is None
    assert d["eyes"]["feature_set"] is None
    assert d["eyes"]["n_features"] is None and d["eyes"]["label"] is None
    assert d["book_name"] is None and d["desk"] is None
    assert d["started"] is None and "gate" not in d
    # The book itself and the documented $100k seed are not claims
    # about a run: they stay.
    assert d["book"] == "Book #2" and d["starting_balance"] == 100000


def test_gated_desk_block_empty_manifest_is_null_not_run82():
    d = compact._gated_desk_block({})
    assert d["driver"]["run"] is None and d["driver"]["label"] is None
    assert d["eyes"]["run"] is None and d["eyes"]["champion"] is None
    assert d["eyes"]["feature_set"] is None
    assert d["gate"] == {"brain": None, "run": None,
                         "threshold": None, "label": None}
    assert d["book_name"] is None and d["desk"] is None


def test_ha_desk_block_empty_manifest_is_null_not_pick11():
    d = compact._ha_desk_block({})
    assert d["driver"]["run"] is None
    assert d["eyes"]["run"] is None and d["eyes"]["champion"] is None
    assert d["eyes"]["feature_set"] is None and d["book_name"] is None


def test_champ_desk_block_empty_manifest_is_null_not_era1():
    d = compact._champ_desk_block({})
    assert d["driver"]["run"] is None and d["driver"]["label"] is None
    assert d["eyes"]["run"] is None and d["eyes"]["champion"] is None
    assert d["eyes"]["feature_set"] is None and d["eyes"]["label"] is None
    # Locked policy is the documented default (Kass 2026-12-18),
    # but no era/lock time is fabricated for an empty manifest.
    assert d["seat_policy"] == "locked"
    assert d["book_name"] == "Book #5 — Champions (Locked)"
    assert d["locked_at"] is None


def test_shadow_race_label_null_when_pairing_unknown():
    assert compact._shadow_race_label(compact._shadow_desk_block({})) is None
    assert compact._race_label_plain(compact._ha_desk_block({})) is None
    assert compact._gated_race_label(compact._gated_desk_block({})) is None


def test_b1_race_label_reads_the_seat_manifest(monkeypatch):
    monkeypatch.setattr(compact, "_seat_manifest",
                        lambda: {"seat": {"ppo": {"run_id": 44},
                                          "stacker": {"run_id": 40,
                                                      "feature_set": "prod21"}}})
    assert compact._b1_race_label() == (
        "Book #1 — Driver's Seat (PPO Run 44 driver · "
        "Stacker Run 40 prod21 eyes)")
    monkeypatch.setattr(compact, "_seat_manifest", lambda: {})
    assert compact._b1_race_label() is None


def test_master_identity_book1_labels_null_when_seat_missing(monkeypatch):
    monkeypatch.setattr(compact, "_seat_manifest", lambda: None)
    ident = compact._master_identity_book1()
    assert ident["brain_run"] is None and ident["brain_label"] is None
    assert ident["eyes_run"] is None and ident["eyes_label"] is None
    assert ident["feature_set"] is None


# ---------------------------------------------------------------
# Shadow veto feed: no gate on the seat means no gate to describe.
# ---------------------------------------------------------------

def test_shadow_veto_gate_is_null_when_seat_has_no_gate(
        monkeypatch, tmp_path):
    db = tmp_path / "paper_shadow.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE gate_decisions (id INTEGER PRIMARY KEY,"
                " ts TEXT, side INTEGER, proba REAL, verdict TEXT)")
    con.commit()
    con.close()
    manifest = tmp_path / "shadow_seat.json"
    manifest.write_text(json.dumps({
        "driver": {"brain": "PPO", "run_id": 44},
        "eyes": {"brain": "Stacker", "run_id": 119,
                 "champion": "Champion #11", "feature_set": "ha10",
                 "n_features": 10}}))
    monkeypatch.setattr(compact, "SHADOW_DB", db)
    monkeypatch.setattr(compact, "SHADOW_MANIFEST", manifest)
    v = compact.build_shadow_veto()
    assert v["gate"] is None and v["total"] == 0


# ---------------------------------------------------------------
# Race headlines / deltas: an empty book is unknown, not flat.
# ---------------------------------------------------------------

def test_race_headline_empty_curve_is_null_not_seed():
    assert compact._race_headline([], 100000) == {
        "eq": None, "pnl": None, "pct": None}
    assert compact._race_headline([["t", None]], 100000) == {
        "eq": None, "pnl": None, "pct": None}
    assert compact._race_headline([["t", 101000.0]], 100000) == {
        "eq": 101000.0, "pnl": 1000.0, "pct": 1.0}


def test_race_delta_null_when_either_side_unknown():
    assert compact._race_delta(None, 1.0) is None
    assert compact._race_delta(1.0, None) is None
    assert compact._race_delta(2.5, 1.0) == 1.5


# ---------------------------------------------------------------
# WFE: unknown pairing / unknown live age.
# ---------------------------------------------------------------

def test_wfe_block_unknown_pairing_and_days(monkeypatch, tmp_path):
    db = tmp_path / "paper_shadow.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE trades(id INTEGER PRIMARY KEY, ts TEXT,"
                " side TEXT, price REAL, qty REAL, fee REAL,"
                " cash_after REAL, btc_after REAL, reason TEXT,"
                " context TEXT)")
    con.commit()
    con.close()
    monkeypatch.setattr(compact, "SHADOW_DB", db)
    monkeypatch.setattr(compact, "_all_runs_desc", lambda: [{
        "id": 66, "ts": "2026-10-25T22:00:00", "kind": "ppo",
        "promoted": False,
        "metrics": {"family": "scored_eyes_ppo",
                    "champion": {"score": 39.76, "total_pnl": 461.81}}}])
    w = compact._wfe_block({}, {"pnl": 0.0, "pct": 0.0})
    assert w["pair"] == [None, None]
    assert w["days"] is None and w["ratio"] is None


# ---------------------------------------------------------------
# snapshot.py: undefined journal stats are null, not 0.0.
# ---------------------------------------------------------------

def _empty_trades_con(tmp_path):
    db = tmp_path / "paper.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE trades (id INTEGER PRIMARY KEY, ts TEXT,"
                " side TEXT, price REAL, qty REAL, fee REAL,"
                " cash_after REAL, btc_after REAL, reason TEXT,"
                " context TEXT)")
    con.execute("CREATE TABLE equity (ts TEXT, equity REAL, cash REAL,"
                " btc REAL, price REAL)")
    con.commit()
    return con


def test_trade_stats_zero_trades_are_null_not_zero(tmp_path):
    con = _empty_trades_con(tmp_path)
    stats = snapshot.trade_stats(con)
    assert stats["total_trades"] == 0 and stats["net_pnl"] == 0.0
    assert stats["win_pct"] is None
    assert stats["profit_factor"] is None
    assert stats["avg_win"] is None and stats["avg_loss"] is None
    assert stats["expectancy"] is None
    con.close()


def test_daily_calendar_gap_day_win_pct_is_null(tmp_path):
    con = _empty_trades_con(tmp_path)
    # Two closed round trips, Nov 1 and Nov 3: Nov 2 is a gap day.
    con.executemany(
        "INSERT INTO trades VALUES (?,?,?,?,?,?,?,?,?,?)", [
            (1, "2026-11-01T10:00:00", "BUY", 100.0, 1.0, 0.0,
             0, 0, "x", None),
            (2, "2026-11-01T11:00:00", "SELL", 110.0, 1.0, 0.0,
             0, 0, "x", None),
            (3, "2026-11-03T10:00:00", "BUY", 100.0, 1.0, 0.0,
             0, 0, "x", None),
            (4, "2026-11-03T11:00:00", "SELL", 90.0, 1.0, 0.0,
             0, 0, "x", None)])
    con.commit()
    cal = snapshot.daily_calendar(con)
    assert [c["date"] for c in cal] == [
        "2026-11-01", "2026-11-02", "2026-11-03"]
    assert cal[1]["trades"] == 0 and cal[1]["pnl"] == 0.0
    assert cal[1]["win_pct"] is None
    assert cal[0]["win_pct"] == 100.0 and cal[2]["win_pct"] == 0.0
    con.close()


def test_flat_day_reward_is_zero_not_minus_one(tmp_path):
    con = _empty_trades_con(tmp_path)
    # One equity row: the day's open == close, so day_pnl == 0.
    con.execute("INSERT INTO equity VALUES (?,?,?,?,?)",
                ("2031-01-01T12:00:00", 100000.0, 100000.0, 0.0, 77000.0))
    con.commit()
    con.close()
    state = tmp_path / "state.json"
    state.write_text("{}")
    snap = snapshot.build_trading_snapshot(db_path=tmp_path / "paper.db",
                                           state_path=state)
    assert snap["day_pnl"] == 0.0
    assert snap["day_reward"] == 0


def test_unrealized_pct_null_when_position_has_no_entry(tmp_path):
    con = _empty_trades_con(tmp_path)
    con.execute("INSERT INTO equity VALUES (?,?,?,?,?)",
                ("2031-01-01T12:00:00", 100000.0, 60000.0, 0.5, 77000.0))
    con.commit()
    con.close()
    state = tmp_path / "state.json"
    state.write_text("{}")
    snap = snapshot.build_trading_snapshot(db_path=tmp_path / "paper.db",
                                           state_path=state)
    assert snap["position"] == "LONG"
    assert snap["unrealized_pct"] is None


def test_flat_reward_history_day_is_zero(tmp_path, monkeypatch):
    db = tmp_path / "paper.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE equity (ts TEXT, equity REAL, cash REAL,"
                " btc REAL, price REAL)")
    con.execute("INSERT INTO equity VALUES (?,?,?,?,?)",
                ("2031-01-01T10:00:00", 100000.0, 100000.0, 0.0, 77000.0))
    con.execute("INSERT INTO equity VALUES (?,?,?,?,?)",
                ("2031-01-01T11:00:00", 100000.0, 100000.0, 0.0, 77000.0))
    con.commit()
    con.close()
    monkeypatch.setattr(snapshot, "DATA", tmp_path)
    snap = snapshot.build_training_snapshot()
    assert snap["reward_history"] == [
        {"date": "2031-01-01", "reward": 0, "pnl": 0.0}]


# ---------------------------------------------------------------
# Friction: no decision price means undefined drift, not 0.0.
# ---------------------------------------------------------------

def test_friction_drift_null_with_no_priced_fills(tmp_path):
    con = _empty_trades_con(tmp_path)
    con.execute("INSERT INTO trades VALUES (?,?,?,?,?,?,?,?,?,?)",
                (1, "2026-11-01T10:00:00", "BUY", 100.0, 1.0, 5.0,
                 0, 0, "x", None))
    con.execute("INSERT INTO equity VALUES (?,?,?,?,?)",
                ("2026-11-02T10:00:00", 0.0, 0.0, 0.0, 100.0))
    con.commit()
    out = compact._friction_and_risk(con)
    assert out["friction"]["n"] == 0 and out["friction"]["excl"] == 1
    assert out["friction"]["drift_bps"] is None
    assert out["friction"]["drift_usd"] is None
    # Equity 0 leaves exposure undefined too.
    assert out["risk"]["exp"] is None
    con.close()


# ---------------------------------------------------------------
# Master book: exposure / unrealized nulls.
# ---------------------------------------------------------------

def _master_book(tmp_path, equity_row):
    con = _empty_trades_con(tmp_path)
    con.execute("INSERT INTO equity VALUES (?,?,?,?,?)", equity_row)
    con.commit()
    con.close()
    state = tmp_path / "state.json"
    state.write_text("{}")
    return compact._master_book(
        "bookX", tmp_path / "paper.db", state,
        {"brain_run": 1, "brain_label": "PPO · Run 1", "eyes_run": 2,
         "eyes_label": "Stacker · Run 2", "feature_set": "prod21",
         "indicators_n": 21, "gate_run": None, "gate_threshold": None},
        kind="driver", label="Book X", start_equity=100000.0,
        include_vision=False)


def test_master_book_exposure_null_when_equity_zero(tmp_path):
    book = _master_book(
        tmp_path, ("2031-01-01T12:00:00", 0.0, 0.0, 0.0, 77000.0))
    assert book["exposure_pct"] is None


def test_master_book_unrealized_null_when_entry_unknown(tmp_path):
    book = _master_book(
        tmp_path, ("2031-01-01T12:00:00", 100000.0, 60000.0, 0.5, 77000.0))
    assert book["unrealized"] is None


def test_master_book_unrealized_zero_when_flat(tmp_path):
    book = _master_book(
        tmp_path, ("2031-01-01T12:00:00", 100000.0, 100000.0, 0.0, 77000.0))
    assert book["unrealized"] == 0.0


# ---------------------------------------------------------------
# Compact trading feed: a missing BTC price is null, not a crash.
# ---------------------------------------------------------------

def test_compact_trading_btc_price_null_when_price_unknown(monkeypatch):
    fresh = {
        "as_of": "2026-11-24T00:00:00", "status": "live",
        "btc_price": None, "equity": 100000.0, "cash": 100000.0,
        "btc": 0.0, "btc_value": 0.0, "position": "FLAT",
        "entry_price": None, "stop_price": None, "stop_anchor": None,
        "stop_trailing": 0, "unrealized_pct": 0.0, "day_pnl": 0.0,
        "day_reward": 0, "agent_stance": None, "stacker_p_up": None,
        "last_candle": None,
        "trade_stats": {"total_trades": 0, "net_pnl": 0.0,
                        "win_pct": None, "profit_factor": None,
                        "avg_win": None, "avg_loss": None,
                        "expectancy": None, "gross_profit": 0.0,
                        "gross_loss": 0.0},
        "daily_calendar": [],
        "activity": {"trades_today": 0, "trades_7d": 0, "trades_total": 0,
                     "last_trade_ts": None, "days_since_last_trade": None,
                     "candles_total": 0, "candles_today": 0, "streak": 0},
        "equity_curve": [], "drawdown_curve": [], "recent_trades": []}
    # compact.py imports the snapshot module as src.dashboards.snapshot
    # -- patch the object compact actually calls, not the dashboards.*
    # alias this file imported.
    monkeypatch.setattr(compact.snapshot, "build_trading_snapshot",
                        lambda: fresh)
    out = compact.build_compact_trading()
    assert out["btc_price"] is None and out["equity"] == 100000.0

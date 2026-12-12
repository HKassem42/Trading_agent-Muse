"""Tests for src/dashboards/verify_push.py — the scripted push verifier.

Every case replays a real slip shape from the incident record:
  - timestamp off by one day (2026-11-24 20:07 run)
  - missing row + wrong exposure (2026-11-24 20:22 run)
  - extra null element in a decision row (2026-11-24 12:37 run)
  - price string where a reason belongs (2026-11-22 18:07 run)
plus the clean cases the verifier must NOT flag: JSON int/float
normalisation (0.0 -> 0) and float representation noise.
"""

import json
import subprocess
import sys

import pytest

VERIFY = [sys.executable, "-m", "src.dashboards.verify_push"]


def _run(feed, stored, tmp_path, extra=None):
    feed_f = tmp_path / "feed.json"
    stored_f = tmp_path / "stored.json"
    feed_f.write_text(json.dumps(feed))
    stored_f.write_text(json.dumps(stored))
    cmd = VERIFY + [
        "--feed", str(feed_f),
        "--stored", str(stored_f),
        "--run-id", "test",
        "--job", "test",
        "--no-log",
    ]
    if extra:
        cmd += extra
    return subprocess.run(cmd, capture_output=True, text=True)


def _base():
    return {
        "books": [
            {
                "label": "Book #5",
                "decision_log": [
                    ["2026-11-24T23:00:00", 59569.95, 0.5117, "hold", "HOLD",
                     False, "stance_hold", None, None, None,
                     -1.231546, -1.231546, 98932.18, 60523.82, 74.37],
                    ["2026-11-25T00:00:00", 59569.95, 0.5117, "hold", "HOLD",
                     False, "stance_hold", None, None, None,
                     -1.231546, -1.231546, 99142.68, 60523.82, 74.0],
                ],
            }
        ],
        "combined": {"equity": 497168.99},
    }


def test_clean_match(tmp_path):
    assert _run(_base(), _base(), tmp_path).returncode == 0


def test_clean_with_int_float_normalisation(tmp_path):
    stored = _base()
    stored["books"][0]["decision_log"][1][14] = 74  # 74.0 -> 74
    stored["combined"]["equity"] = 497168.99
    assert _run(_base(), stored, tmp_path).returncode == 0


def test_clean_with_float_representation_noise(tmp_path):
    stored = _base()
    stored["books"][0]["decision_log"][0][1] = 59569.95000000001
    assert _run(_base(), stored, tmp_path).returncode == 0


def test_timestamp_off_by_one_day(tmp_path):
    stored = _base()
    stored["books"][0]["decision_log"][1][0] = "2026-11-24T00:00:00"
    r = _run(_base(), stored, tmp_path)
    assert r.returncode == 1
    assert "2026-11-25T00:00:00" in r.stdout
    assert "2026-11-24T00:00:00" in r.stdout


def test_missing_row_and_wrong_exposure(tmp_path):
    stored = _base()
    del stored["books"][0]["decision_log"][1]
    stored["books"][0]["decision_log"][0][14] = 74
    r = _run(_base(), stored, tmp_path)
    assert r.returncode == 1
    assert "2 rows" in r.stdout and "1 rows" in r.stdout
    assert "74.37" in r.stdout


def test_extra_null_element_in_row(tmp_path):
    stored = _base()
    stored["books"][0]["decision_log"][0].append(None)
    r = _run(_base(), stored, tmp_path)
    assert r.returncode == 1
    assert "15 rows" in r.stdout and "16 rows" in r.stdout


def test_price_string_where_reason_belongs(tmp_path):
    stored = _base()
    stored["books"][0]["decision_log"][0][6] = "59569.95"
    r = _run(_base(), stored, tmp_path)
    assert r.returncode == 1
    assert "stance_hold" in r.stdout


def test_missing_stored_path_fails_closed(tmp_path):
    r = _run(_base(), _base(), tmp_path, extra=["--stored-path", "nonexistent"])
    assert r.returncode == 2


def test_stored_path_selects_section(tmp_path):
    # Feed file is the snapshot JSON itself; the stored desk state wraps
    # it under "snapshot".
    feed = {"equity": 100000.0}
    stored = {"snapshot": {"equity": 100000}, "other": {}}
    r = _run(feed, stored, tmp_path, extra=["--stored-path", "snapshot"])
    assert r.returncode == 0


def test_subset_ignores_stored_only_keys(tmp_path):
    # Ledger feed is a partial update: only its own keys are compared.
    feed = {"ledger": [["2026-11-24T00:00:00", "buy", 59569.95, 0.25]], "closed": []}
    stored = {"ledger": [["2026-11-24T00:00:00", "buy", 59569.95, 0.25]],
              "closed": [], "snapshot": {"equity": 1}, "market": {}}
    r = _run(feed, stored, tmp_path, extra=["--subset"])
    assert r.returncode == 0


def test_subset_catches_a_changed_fill(tmp_path):
    feed = {"ledger": [["2026-11-24T00:00:00", "buy", 59569.95, 0.25]], "closed": []}
    stored = {"ledger": [["2026-11-24T00:00:00", "buy", 59569.95, 0.5]],
              "closed": [], "snapshot": {"equity": 1}}
    r = _run(feed, stored, tmp_path, extra=["--subset"])
    assert r.returncode == 1
    assert "0.25" in r.stdout and "0.5" in r.stdout


def test_match_rows_part_against_merged_section(tmp_path):
    # market0 part (48 candles) vs the desk's merged 96-candle market.
    feed = {"candles": [
        ["2026-11-24T00:00:00", 59000.0, 59100.0, 58900.0, 59050.0, 12.5],
        ["2026-11-24T01:00:00", 59050.0, 59200.0, 59000.0, 59150.0, 9.1],
    ]}
    stored = {"candles": [
        ["2026-11-24T00:00:00", 59000.0, 59100.0, 58900.0, 59050.0, 12.5],
        ["2026-11-24T01:00:00", 59050.0, 59200.0, 59000.0, 59150.0, 9.1],
        ["2026-11-24T02:00:00", 59150.0, 59300.0, 59100.0, 59250.0, 7.7],
    ]}
    r = _run(feed, stored, tmp_path, extra=[
        "--feed-path", "candles", "--stored-path", "candles", "--match-rows"])
    assert r.returncode == 0


def test_match_rows_catches_a_changed_candle(tmp_path):
    feed = {"candles": [
        ["2026-11-24T00:00:00", 59000.0, 59100.0, 58900.0, 59050.0, 12.5],
    ]}
    stored = {"candles": [
        ["2026-11-24T00:00:00", 59000.0, 59100.0, 58900.0, 59050.0, 12.6],
    ]}
    r = _run(feed, stored, tmp_path, extra=[
        "--feed-path", "candles", "--stored-path", "candles", "--match-rows"])
    assert r.returncode == 1
    assert "12.5" in r.stdout and "12.6" in r.stdout


def test_match_rows_catches_a_missing_candle(tmp_path):
    feed = {"candles": [
        ["2026-11-24T00:00:00", 59000.0, 59100.0, 58900.0, 59050.0, 12.5],
        ["2026-11-24T01:00:00", 59050.0, 59200.0, 59000.0, 59150.0, 9.1],
    ]}
    stored = {"candles": [
        ["2026-11-24T00:00:00", 59000.0, 59100.0, 58900.0, 59050.0, 12.5],
    ]}
    r = _run(feed, stored, tmp_path, extra=[
        "--feed-path", "candles", "--stored-path", "candles", "--match-rows"])
    assert r.returncode == 1
    assert "2026-11-24T01:00:00" in r.stdout


def test_stored_slice_compares_one_part_of_a_merged_section(tmp_path):
    # market0 part vs the desk's merged 96-candle market: part 0 is
    # stored candles 0:2 in this miniature.
    feed = {"candles": [[59000.0, 59100.0, 58900.0, 59050.0],
                        [59050.0, 59200.0, 59000.0, 59150.0]]}
    stored = {"candles": [[59000.0, 59100.0, 58900.0, 59050.0],
                          [59050.0, 59200.0, 59000.0, 59150.0],
                          [59150.0, 59300.0, 59100.0, 59250.0]]}
    r = _run(feed, stored, tmp_path, extra=[
        "--feed-path", "candles", "--stored-path", "candles",
        "--stored-slice", "0:2"])
    assert r.returncode == 0


def test_stored_slice_catches_a_changed_candle(tmp_path):
    feed = {"candles": [[59000.0, 59100.0, 58900.0, 59050.0]]}
    stored = {"candles": [[59000.0, 59100.0, 58900.0, 59050.0],
                          [59050.0, 59200.0, 59000.0, 59150.0]]}
    r = _run(feed, stored, tmp_path, extra=[
        "--feed-path", "candles", "--stored-path", "candles",
        "--stored-slice", "1:2"])
    assert r.returncode == 1


# ---------------------------------------------------------------
# Desk normalisation (2026-11-25): the stored shape is not the feed
# shape. These replay the false-positive flood from the first
# protocol runs — the VALUES matched, only the shapes differed.
# ---------------------------------------------------------------

def _market_feed(start=1795230000):
    return {
        "start": start, "step": 3600,
        "candles": [
            [58492, 58492, 56281, 56642, 1993],
            [56642, 56748, 55500, 56221, 2307],
        ],
    }


def _market_stored():
    # The desk accumulates candles since it started: older history
    # BEFORE the feed's window, the feed's two candles, and one newer.
    return {"market": {"candles": [
        {"c": 82853, "h": 82951, "l": 82590, "o": 82852, "t": 1792638000, "v": 173},
        {"c": 56642, "h": 58492, "l": 56281, "o": 58492, "t": 1795230000, "v": 1993},
        {"c": 56221, "h": 56748, "l": 55500, "o": 56642, "t": 1795233600, "v": 2307},
        {"c": 55705, "h": 56422, "l": 55633, "o": 56221, "t": 1795237200, "v": 759},
    ]}}


def test_market_candles_match_by_timestamp_not_position(tmp_path):
    r = _run(_market_feed(), _market_stored(), tmp_path, extra=[
        "--feed-path", "candles", "--stored-path", "market.candles"])
    assert r.returncode == 0


def test_market_candles_ignore_a_wrong_positional_slice(tmp_path):
    # The old bodies sliced stored 0:48 — on an accumulating desk that
    # is the OLDEST candles, not the feed's window. Slices are ignored
    # for market candles; matching is by timestamp.
    r = _run(_market_feed(), _market_stored(), tmp_path, extra=[
        "--feed-path", "candles", "--stored-path", "market.candles",
        "--stored-slice", "0:2"])
    assert r.returncode == 0


def test_market_candles_catch_a_changed_close(tmp_path):
    stored = _market_stored()
    stored["market"]["candles"][2]["c"] = 56222
    r = _run(_market_feed(), stored, tmp_path, extra=[
        "--feed-path", "candles", "--stored-path", "market.candles"])
    assert r.returncode == 1
    assert "56221" in r.stdout and "56222" in r.stdout


def test_market_candles_catch_a_missing_candle(tmp_path):
    stored = _market_stored()
    del stored["market"]["candles"][1]
    r = _run(_market_feed(), stored, tmp_path, extra=[
        "--feed-path", "candles", "--stored-path", "market.candles"])
    assert r.returncode == 1
    assert "1795230000" in r.stdout


def _ledger_feed():
    return {
        "ledger": [
            ["2026-11-23T13:00:00", "BUY", 63785.06, 0.824857, 78.92],
            ["2026-11-22T14:00:00", "SELL", 60841.17, 0.412847, 37.68],
        ],
        "closed": [
            ["2026-11-15T04:00:00", 0.392056, -30.55],
            ["2026-11-19T04:00:00", 0.392887, 400.36],
        ],
    }


def _ledger_stored():
    return {
        "ledger": [
            {"fee": 78.92, "price": 63785.06, "qty": 0.824857, "side": "BUY",
             "ts": "2026-11-23T13:00:00"},
            {"fee": 37.68, "price": 60841.17, "qty": 0.412847, "side": "SELL",
             "ts": "2026-11-22T14:00:00"},
        ],
        "closed": [
            {"close_ts": "2026-11-15T04:00:00", "pnl": -30.55, "qty": 0.392056},
            {"close_ts": "2026-11-19T04:00:00", "pnl": 400.36, "qty": 0.392887},
        ],
        "snapshot": {"equity": 1},
    }


def test_ledger_rows_canonicalise_positional_to_named(tmp_path):
    r = _run(_ledger_feed(), _ledger_stored(), tmp_path, extra=["--subset"])
    assert r.returncode == 0


def test_ledger_rows_catch_a_qty_slip(tmp_path):
    # The 2026-11-24 23:03 live-loop slip: stored 0.451374 vs feed
    # 0.458785 on one row — a value swap from a neighbouring row.
    stored = _ledger_stored()
    stored["ledger"][0]["qty"] = 0.824857
    stored["ledger"][1]["qty"] = 0.824857  # row 2 carries row 1's qty
    r = _run(_ledger_feed(), stored, tmp_path, extra=["--subset"])
    assert r.returncode == 1
    assert "0.412847" in r.stdout


def test_champ_ledger_nested_under_ledger_key(tmp_path):
    # The champions desk stores the ledger feed nested: top-level
    # "ledger" is {"ledger": [...], "closed": [...]}, not two separate
    # top-level keys — so the compare needs --stored-path ledger.
    feed = _ledger_feed()
    stored = {"ledger": _ledger_stored()}
    del stored["ledger"]["snapshot"]
    r = _run(feed, stored, tmp_path, extra=[
        "--stored-path", "ledger", "--subset"])
    assert r.returncode == 0


def _vision_feed():
    return {
        "part": 0,
        "desk": {"book": "Book #3"},
        "groups": {
            "trend": [["Keltner Channel", 45.0]],
            "momentum": [["RSI", 37.0]],
        },
        "p_up": 0.5153,
        "ts": "2026-11-25T02:00:00",
    }


def _vision_stored():
    # The desk strips part/desk on store and MERGES both parts' groups.
    return {"vision": [{
        "groups": {
            "trend": [["Keltner Channel", 45.0]],
            "momentum": [["RSI", 37.0]],
            "volume": [["A/D", 7.0]],
            "other": [["ADR", 99.4]],
        },
        "p_up": 0.5153,
        "ts": "2026-11-25T02:00:00",
    }]}


def test_vision_part_strips_meta_and_merges_groups(tmp_path):
    r = _run(_vision_feed(), _vision_stored(), tmp_path, extra=[
        "--stored-path", "vision[0]", "--subset"])
    assert r.returncode == 0


def test_vision_part_catches_a_changed_group_value(tmp_path):
    stored = _vision_stored()
    stored["vision"][0]["groups"]["trend"][0][1] = 46.0
    r = _run(_vision_feed(), stored, tmp_path, extra=[
        "--stored-path", "vision[0]", "--subset"])
    assert r.returncode == 1
    assert "45.0" in r.stdout and "46.0" in r.stdout


def test_vision_part_catches_a_group_missing_from_stored(tmp_path):
    stored = _vision_stored()
    del stored["vision"][0]["groups"]["trend"]
    r = _run(_vision_feed(), stored, tmp_path, extra=[
        "--stored-path", "vision[0]", "--subset"])
    assert r.returncode == 1


def _trading_feed():
    return {
        "as_of": "2026-11-25T03:50:21+00:00",
        "btc": 0.0,
        "btc_price": 59330.79,
        "btc_value": 0.0,
        "cash": 100146.27,
        "day_pnl": 0.0,
        "day_reward": 0,
        "equity": 100146.27,
        "equity_curve": [
            ["2026-11-24T20:00:00", 100146.27],
            ["2026-11-25T03:00:00", 100146.27],
        ],
        "last_candle": "2026-11-25T03:00:00",
        "position": "FLAT",
        "stacker_p_up": 0.4939,
        "agent_stance": "hold",
        "stop_price": None,
        "trade_stats": {
            "avg_loss": -508.24, "avg_win": 337.82, "gross_loss": 7246.29,
            "gross_profit": 5173.89, "win_pct": 60.53,
        },
        "activity": {
            "candles_today": 23, "last_trade_ts": "2026-11-23T13:00:00",
            "trades_total": 38,
        },
        "daily_calendar": [
            {"date": "2026-11-23", "pnl": -2591.68, "trades": 1, "win_pct": 0},
        ],
    }


def _trading_stored():
    # Book #1's desk stores the transformed snapshot (see verify_push
    # module docstring): renames, equity_history as {equity, t} dicts,
    # and its own derived daily_pnl_pct / trades keys.
    return {"snapshot": {
        "timestamp": "2026-11-25T03:50:21+00:00",
        "btc_quantity": 0,
        "btc_price": 59330.79,
        "cash": 100146.27,
        "daily_pnl": 0.0,
        "daily_pnl_pct": 0,
        "equity": 100146.27,
        "equity_history": [
            {"equity": 100146.27, "t": "2026-11-24T20:00:00"},
            {"equity": 100146.27, "t": "2026-11-25T03:00:00"},
        ],
        "position": "FLAT",
        "stance": "hold",
        "stop_loss": None,
        "starting_balance": 100000,
        "up_probability": 0.4939,
        "trade_stats": {
            "avg_loss": -508.24, "avg_win": 337.82, "win_pct": 60.53,
        },
        "activity": {"candles_today": 23},
        "daily_calendar": [
            {"date": "2026-11-23", "pnl": -2591.68, "trades": 1, "win_pct": 0},
        ],
        "trades": [],
    }}


def test_trading_snapshot_normalises_book1_desk_shape(tmp_path):
    r = _run(_trading_feed(), _trading_stored(), tmp_path, extra=[
        "--feed-name", "trading", "--stored-path", "snapshot"])
    assert r.returncode == 0


def test_trading_snapshot_still_catches_a_changed_equity(tmp_path):
    stored = _trading_stored()
    stored["snapshot"]["equity"] = 100146.28
    r = _run(_trading_feed(), stored, tmp_path, extra=[
        "--feed-name", "trading", "--stored-path", "snapshot"])
    assert r.returncode == 1
    assert "100146.27" in r.stdout


def test_trading_snapshot_still_catches_a_changed_history_point(tmp_path):
    stored = _trading_stored()
    stored["snapshot"]["equity_history"][0]["equity"] = 100146.28
    r = _run(_trading_feed(), stored, tmp_path, extra=[
        "--feed-name", "trading", "--stored-path", "snapshot"])
    assert r.returncode == 1


def test_trading_snapshot_stacker_p_up_renamed_to_up_probability(tmp_path):
    # Production shape (2026-11-25 live validation): the feed carries
    # stacker_p_up only; the desk stores it as up_probability. The
    # rename is compared, so a changed stored value still fails.
    feed = _trading_feed()
    stored = _trading_stored()
    stored["snapshot"]["starting_balance"] = 100000
    stored["snapshot"]["up_probability"] = 0.4939
    r = _run(feed, stored, tmp_path, extra=[
        "--feed-name", "trading", "--stored-path", "snapshot"])
    assert r.returncode == 0
    stored["snapshot"]["up_probability"] = 0.5
    r = _run(feed, stored, tmp_path, extra=[
        "--feed-name", "trading", "--stored-path", "snapshot"])
    assert r.returncode == 1
    assert "0.4939" in r.stdout


def test_trading_snapshot_starting_balance_is_desk_derived(tmp_path):
    # starting_balance is not in the feed at all — the desk derives it
    # (100000). It is ignored on the stored side, documented, not
    # silently compared against nothing.
    feed = _trading_feed()
    stored = _trading_stored()
    stored["snapshot"]["starting_balance"] = 99999
    r = _run(feed, stored, tmp_path, extra=[
        "--feed-name", "trading", "--stored-path", "snapshot"])
    assert r.returncode == 0


def test_trading_snapshot_win_pct_null_equals_zero_on_no_trade_days(tmp_path):
    # The feed nulls win_pct on zero-trade days; the desk stores 0.
    # That representation difference is not a slip.
    feed = _trading_feed()
    feed["daily_calendar"] = [
        {"date": "2026-11-23", "pnl": 0, "trades": 0, "win_pct": None},
    ]
    stored = _trading_stored()
    stored["snapshot"]["daily_calendar"] = [
        {"date": "2026-11-23", "pnl": 0, "trades": 0, "win_pct": 0},
    ]
    r = _run(feed, stored, tmp_path, extra=[
        "--feed-name", "trading", "--stored-path", "snapshot"])
    assert r.returncode == 0


def test_trading_snapshot_win_pct_null_on_traded_day_still_fails(tmp_path):
    # A null win_pct on a day WITH trades is a genuine data problem,
    # not a representation quirk — it must fail loudly.
    feed = _trading_feed()
    feed["daily_calendar"] = [
        {"date": "2026-11-23", "pnl": -2591.68, "trades": 1, "win_pct": None},
    ]
    stored = _trading_stored()
    stored["snapshot"]["daily_calendar"] = [
        {"date": "2026-11-23", "pnl": -2591.68, "trades": 1, "win_pct": 0},
    ]
    r = _run(feed, stored, tmp_path, extra=[
        "--feed-name", "trading", "--stored-path", "snapshot"])
    assert r.returncode == 1


def _gated_snapshot_pair():
    # Gated desk, 2026-11-27 17:03 EST run: the feed carries top-level
    # status 'live' and a desk block WITHOUT status; the desk derives
    # desk.status from the top-level status on store.
    feed = {
        "status": "live",
        "equity": 100960.53,
        "cash": 126526.69,
        "btc": -0.428087,
        "desk": {"book": "Book #3", "driver": {"run": 99}},
    }
    stored = {"snapshot": {
        "status": "live",
        "equity": 100960.53,
        "cash": 126526.69,
        "btc": -0.428087,
        "desk": {"book": "Book #3", "driver": {"run": 99}, "status": "live"},
    }}
    return feed, stored


def test_snapshot_desk_status_derived_from_top_level_status(tmp_path):
    # The desk copies the snapshot's top-level status into desk.status
    # on store; the feed never carries it there. That derivation is
    # not a slip — but only when the stored value EQUALS the feed's
    # top-level status.
    feed, stored = _gated_snapshot_pair()
    r = _run(feed, stored, tmp_path, extra=[
        "--feed-name", "gated", "--stored-path", "snapshot"])
    assert r.returncode == 0


def test_snapshot_desk_status_mismatch_still_fails(tmp_path):
    # A stored desk.status that does NOT match the feed's top-level
    # status is a genuine mismatch, not a derivation — it must fail.
    feed, stored = _gated_snapshot_pair()
    stored["snapshot"]["desk"]["status"] = "paused"
    r = _run(feed, stored, tmp_path, extra=[
        "--feed-name", "gated", "--stored-path", "snapshot"])
    assert r.returncode == 1
    assert "desk.status" in r.stdout


def test_snapshot_desk_status_present_in_feed_is_compared(tmp_path):
    # If the feed DOES carry desk.status, it is compared as-is — a
    # changed stored value is a slip, not a derivation.
    feed, stored = _gated_snapshot_pair()
    feed["desk"]["status"] = "live"
    stored["snapshot"]["desk"]["status"] = "paused"
    r = _run(feed, stored, tmp_path, extra=[
        "--feed-name", "gated", "--stored-path", "snapshot"])
    assert r.returncode == 1
    assert "desk.status" in r.stdout


def _ha_race_pair():
    # HA desk race, 2026-11-27 17:13 EST run: the race feed carries
    # NO top-level status at all; the desk stamps desk.status='live'
    # into the stored desk block on store (derived from the snapshot's
    # status, which the snapshot block verifies separately).
    feed = {
        "b4": {"equity": 96602.48},
        "b1": {"equity": 99648.65},
        "desk": {"book": "Book #4", "driver": {"run": 44}},
    }
    stored = {"race": {
        "b4": {"equity": 96602.48},
        "b1": {"equity": 99648.65},
        "desk": {"book": "Book #4", "driver": {"run": 44}, "status": "live"},
    }}
    return feed, stored


def test_race_desk_status_live_is_desk_derived(tmp_path):
    # A stored-only desk.status of 'live' in a section whose feed
    # carries no top-level status is the desk's own liveness label,
    # not feed data — the snapshot block verifies the desk's actual
    # status via its top-level status every run.
    feed, stored = _ha_race_pair()
    r = _run(feed, stored, tmp_path, extra=[
        "--feed-name", "ha_race", "--stored-path", "race"])
    assert r.returncode == 0


def test_race_desk_status_paused_still_fails(tmp_path):
    # 'live' is the only stored-only desk.status the verifier excuses.
    # A 'paused' stamp is a real state difference and must fail.
    feed, stored = _ha_race_pair()
    stored["race"]["desk"]["status"] = "paused"
    r = _run(feed, stored, tmp_path, extra=[
        "--feed-name", "ha_race", "--stored-path", "race"])
    assert r.returncode == 1
    assert "desk.status" in r.stdout


def _gated_veto_pair():
    # Gated desk veto, 2026-11-27 17:18 EST run: the veto feed's
    # top-level gate carries run/threshold/label only; the desk copies
    # the feed's desk.gate.brain into the stored top-level gate block.
    feed = {
        "total": 107, "taken": 37, "vetoed": 70,
        "gate": {"run": 82, "threshold": 0.55,
                 "label": "Gate: Meta-Label · Run 82 · veto entries below 0.55"},
        "desk": {"book": "Book #3",
                 "gate": {"brain": "Meta-Label (LightGBM)", "run": 82,
                          "threshold": 0.55,
                          "label": "Gate: Meta-Label · Run 82 · veto entries below 0.55"}},
        "rows": [],
    }
    stored = {"veto": {
        "total": 107, "taken": 37, "vetoed": 70,
        "gate": {"brain": "Meta-Label (LightGBM)", "run": 82, "threshold": 0.55,
                 "label": "Gate: Meta-Label · Run 82 · veto entries below 0.55"},
        "desk": {"book": "Book #3",
                 "gate": {"brain": "Meta-Label (LightGBM)", "run": 82,
                          "threshold": 0.55,
                          "label": "Gate: Meta-Label · Run 82 · veto entries below 0.55"}},
        "rows": [],
    }}
    return feed, stored


def test_veto_gate_brain_derived_from_desk_gate_brain(tmp_path):
    # A stored-only top-level gate.brain that equals the feed's own
    # desk.gate.brain is the desk copying its known gate identity
    # into the stored gate block — not a slip.
    feed, stored = _gated_veto_pair()
    r = _run(feed, stored, tmp_path, extra=[
        "--feed-name", "gated_veto", "--stored-path", "veto"])
    assert r.returncode == 0


def test_veto_gate_brain_mismatch_still_fails(tmp_path):
    # A stored gate.brain that does NOT equal the feed's
    # desk.gate.brain is a genuine mismatch and must fail.
    feed, stored = _gated_veto_pair()
    stored["veto"]["gate"]["brain"] = "Random Forest"
    r = _run(feed, stored, tmp_path, extra=[
        "--feed-name", "gated_veto", "--stored-path", "veto"])
    assert r.returncode == 1
    assert "gate.brain" in r.stdout


def _gated_veto_pair_no_top_level_gate():
    # Gated desk veto, 2026-12-04 19:03 EST run: the desk stores the
    # veto feed's top-level gate ONLY under desk.gate — the stored
    # veto section carries no top-level gate key at all, while the
    # identical identity sits in stored desk.gate.
    feed, stored = _gated_veto_pair()
    stored["veto"].pop("gate")
    return feed, stored


def test_veto_gate_stored_only_under_desk_gate_is_not_a_slip(tmp_path):
    # No top-level stored gate, but the identical identity (run /
    # threshold / label, plus brain) sits in stored desk.gate — every
    # value the top-level gate carries is verified at its stored
    # location, so nothing is lost or misrepresented.
    feed, stored = _gated_veto_pair_no_top_level_gate()
    r = _run(feed, stored, tmp_path, extra=[
        "--feed-name", "gated_veto", "--stored-path", "veto"])
    assert r.returncode == 0


def test_veto_gate_top_level_disagrees_with_desk_gate_still_fails(tmp_path):
    # The excuse fires only when the feed's top-level gate matches
    # the stored desk.gate: a top-level threshold that disagrees
    # with where the desk stores it is a genuine mismatch.
    feed, stored = _gated_veto_pair_no_top_level_gate()
    feed["gate"]["threshold"] = 0.51
    r = _run(feed, stored, tmp_path, extra=[
        "--feed-name", "gated_veto", "--stored-path", "veto"])
    assert r.returncode == 1
    assert "gate" in r.stdout


def test_veto_gate_stored_desk_gate_threshold_mismatch_still_fails(tmp_path):
    # A stored desk.gate threshold that differs from the feed's is a
    # genuine mismatch, not a derivation — it must fail loudly.
    feed, stored = _gated_veto_pair_no_top_level_gate()
    stored["veto"]["desk"]["gate"]["threshold"] = 0.51
    r = _run(feed, stored, tmp_path, extra=[
        "--feed-name", "gated_veto", "--stored-path", "veto"])
    assert r.returncode == 1
    assert "gate" in r.stdout


def _shadow_snapshot_pair():
    # Shadow desk snapshot, 2026-11-28 01:26Z run: the feed carries
    # paper + starting_balance ONLY inside the desk block (no
    # top-level keys); the desk hoists both to the stored top level
    # on store and strips desk.paper from the stored desk block.
    feed = {
        "status": "live",
        "equity": 96984.67,
        "cash": 96984.67,
        "btc": 0.0,
        "desk": {"book": "Book #2", "driver": {"run": 44},
                 "paper": 1, "starting_balance": 100000},
    }
    stored = {"snapshot": {
        "status": "live",
        "equity": 96984.67,
        "cash": 96984.67,
        "btc": 0,
        "paper": 1,
        "starting_balance": 100000,
        "desk": {"book": "Book #2", "driver": {"run": 44},
                 "starting_balance": 100000},
    }}
    return feed, stored


def test_snapshot_desk_paper_and_starting_balance_hoisted_to_top_level(tmp_path):
    # The desk hoists desk.paper / desk.starting_balance to the stored
    # top level (and strips desk.paper from the stored desk block).
    # That derivation is not a slip — but only when the stored values
    # EQUAL the feed's desk values.
    feed, stored = _shadow_snapshot_pair()
    r = _run(feed, stored, tmp_path, extra=[
        "--feed-name", "shadow", "--stored-path", "snapshot"])
    assert r.returncode == 0


def test_snapshot_hoisted_paper_mismatch_still_fails(tmp_path):
    # A stored top-level paper that does NOT equal the feed's
    # desk.paper is a genuine mismatch, not a derivation.
    feed, stored = _shadow_snapshot_pair()
    stored["snapshot"]["paper"] = 0
    r = _run(feed, stored, tmp_path, extra=[
        "--feed-name", "shadow", "--stored-path", "snapshot"])
    assert r.returncode == 1
    assert "paper" in r.stdout


def test_snapshot_hoisted_starting_balance_mismatch_still_fails(tmp_path):
    # A stored top-level starting_balance that does NOT equal the
    # feed's desk.starting_balance is a genuine mismatch.
    feed, stored = _shadow_snapshot_pair()
    stored["snapshot"]["starting_balance"] = 50000
    r = _run(feed, stored, tmp_path, extra=[
        "--feed-name", "shadow", "--stored-path", "snapshot"])
    assert r.returncode == 1
    assert "starting_balance" in r.stdout


def _training_snapshot_pair():
    # Training snapshot, 2026-11-28 00:18 EST run: the feed carries
    # reads.c2 = null (no second scored frame); the desk drops
    # null-valued keys on store, so the stored snapshot has no c2.
    feed = {
        "as_of": "2026-11-28T05:23:58+00:00",
        "runs": [{"i": 158, "k": "stacker", "p": 0, "s": 0.5316}],
        "models_total": 128,
        "reads": {"p21": [["body_pct", "Candle body", 0]], "c2": None},
    }
    stored = {"snapshot": {
        "as_of": "2026-11-28T05:23:58+00:00",
        "runs": [{"i": 158, "k": "stacker", "p": 0, "s": 0.5316}],
        "models_total": 128,
        "reads": {"p21": [["body_pct", "Candle body", 0]]},
    }}
    return feed, stored


def test_training_snapshot_feed_null_key_dropped_by_desk_is_not_a_slip(tmp_path):
    # A feed key whose value is null and which the stored side omits
    # is the desk dropping nulls on store — not a slip. The value is
    # null either way, so nothing is misrepresented.
    feed, stored = _training_snapshot_pair()
    r = _run(feed, stored, tmp_path, extra=[
        "--feed-name", "training", "--stored-path", "snapshot"])
    assert r.returncode == 0
    assert "reads.c2" in r.stdout


def test_training_snapshot_feed_null_key_present_with_value_still_fails(tmp_path):
    # If the stored side DOES carry the key with a non-null value
    # while the feed says null, that is a genuine mismatch.
    feed, stored = _training_snapshot_pair()
    stored["snapshot"]["reads"]["c2"] = "scored102"
    r = _run(feed, stored, tmp_path, extra=[
        "--feed-name", "training", "--stored-path", "snapshot"])
    assert r.returncode == 1
    assert "reads.c2" in r.stdout


def test_training_snapshot_feed_non_null_key_missing_from_stored_still_fails(tmp_path):
    # A feed key with a real (non-null) value that the stored side
    # omits is a genuine mismatch — the excuse covers nulls only.
    feed, stored = _training_snapshot_pair()
    feed["reads"]["c2"] = "scored102"
    r = _run(feed, stored, tmp_path, extra=[
        "--feed-name", "training", "--stored-path", "snapshot"])
    assert r.returncode == 1
    assert "reads.c2" in r.stdout

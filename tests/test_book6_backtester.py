"""Book #6 backtester — adversarial tests written BEFORE implementation.

Hand-computed pins for the design v2.1 exit policy: next-open fills,
pessimistic same-bar stop ordering, gap-through-stop fills at open,
1R = max(sigma24 HAR, 2%), risk 0.5%/1R, BE+0.30% at +1R (next bar),
2xATR trail after +2R, pyramid winners only at 6h decisions cap 75%,
stale 96h < +0.5R, 12h same-side cooldown, 3-in-72h circuit breaker,
monthly round-trip hard cap, fees = c per side on every fill.

Reference trade: equity $100k, entry 100, R=2% -> risk $500,
qty = 500/(0.02*100) = 250, notional $25k (25%), stop 98 (long).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from book6 import backtester as bt   # noqa: E402
from book6.config import Book6Config  # noqa: E402

T0 = pd.Timestamp("2026-01-05 00:00")   # a 6h decision boundary


def bars(n=200, overrides=None, start=T0, price=100.0):
    t = pd.date_range(start, periods=n, freq="h")
    df = pd.DataFrame({"open": price, "high": price + 0.4,
                       "low": price - 0.4, "close": price,
                       "volume": 10.0, "is_gap": False}, index=t)
    for h, (o, hi, lo, c) in (overrides or {}).items():
        df.iloc[h, df.columns.get_indexer(
            ["open", "high", "low", "close"])] = [o, hi, lo, c]
    return df


def decisions(*rows):
    """rows: (hours_after_T0, side)"""
    idx = pd.DatetimeIndex([T0 + pd.Timedelta(hours=h) for h, _ in rows])
    return pd.DataFrame({"side": [s for _, s in rows]}, index=idx)


def aux_for(dec, sigma=0.01, atr=1.0):
    return pd.DataFrame({"sigma24_har": sigma, "atr": atr}, index=dec.index)


def run(df, dec, cfg=None, sigma=0.01, atr=1.0):
    return bt.run_backtest(df, dec, cfg or Book6Config(),
                           aux=aux_for(dec, sigma, atr))


# ------------------------------------------------------------ entry & sizing
def test_entry_next_open_and_risk_sizing():
    # decision formed on close 100; next bar opens 101 -> fill 101, not 100
    df = bars(overrides={0: (101, 101.4, 100.6, 101),
                         1: (101, 101.4, 98.0, 99)})   # stop=101*.98=98.98 hit
    res = run(df, decisions((0, 1)))
    tr = res.trades.iloc[0]
    assert tr["entry_price"] == 101.0
    assert tr["qty"] == pytest.approx(500 / (0.02 * 101))
    assert tr["exit_price"] == pytest.approx(98.98)
    assert tr["exit_reason"] == "stop"


def test_sigma_above_floor_widens_r_and_shrinks_size():
    df = bars(overrides={1: (100, 100.4, 95.9, 96)})   # stop 96 hit
    res = run(df, decisions((0, 1)), sigma=0.04)        # R=4%
    tr = res.trades.iloc[0]
    assert tr["r_frac"] == pytest.approx(0.04)
    assert tr["qty"] == pytest.approx(500 / (0.04 * 100))   # 125, 12.5% notional
    assert tr["exit_price"] == pytest.approx(96.0)


def test_stop_out_hand_math_and_r_multiple():
    df = bars(overrides={1: (100, 100.4, 97.5, 98)})
    res = run(df, decisions((0, 1)))
    tr = res.trades.iloc[0]
    gross = 250 * (98 - 100)                       # -500 = -1R gross
    fees = 0.0015 * (250 * 100 + 250 * 98)         # 74.25
    assert tr["gross_pnl"] == pytest.approx(gross)
    assert tr["fees"] == pytest.approx(fees)
    assert tr["net_pnl"] == pytest.approx(gross - fees)
    assert tr["r_multiple"] == pytest.approx((gross - fees) / 500)
    assert res.stats["final_equity"] == pytest.approx(100_000 + gross - fees)


def test_pessimistic_same_bar_stop_beats_profit_lock():
    # bar touches BOTH stop 98 and +1R 102: stop fills, no BE ratchet
    df = bars(overrides={1: (100, 102.5, 97.5, 101)})
    res = run(df, decisions((0, 1)))
    tr = res.trades.iloc[0]
    assert tr["exit_reason"] == "stop"
    assert tr["exit_price"] == pytest.approx(98.0)
    assert tr["tranches"] == 1


def test_gap_through_stop_fills_at_open_not_stop():
    df = bars(overrides={1: (95, 95.4, 94.6, 95)})     # opens below stop
    res = run(df, decisions((0, 1)))
    assert res.trades.iloc[0]["exit_price"] == pytest.approx(95.0)


def test_short_mirror_stop_and_be():
    df = bars(overrides={1: (100, 100.4, 97.9, 98),    # +1R for short (98)
                         2: (99, 99.8, 98.6, 99.5)})   # BE stop 99.70 hit
    res = run(df, decisions((0, -1)))
    tr = res.trades.iloc[0]
    assert tr["exit_price"] == pytest.approx(99.70)
    assert tr["exit_reason"] == "stop_be"
    assert tr["gross_pnl"] == pytest.approx(250 * (100 - 99.70))


# ------------------------------------------------------------- profit lock
def test_breakeven_plus_fees_at_plus_1r_next_bar():
    df = bars(overrides={1: (100, 102.1, 99.5, 102),   # +1R touched
                         2: (101, 101.2, 100.2, 100.5)})  # BE stop 100.30 hit
    res = run(df, decisions((0, 1)))
    tr = res.trades.iloc[0]
    assert tr["exit_price"] == pytest.approx(100.30)
    assert tr["exit_reason"] == "stop_be"
    # gross +75, fees 37.50 + 37.6125 -> net a hair negative: BE+0.30%
    # covers the 0.30% round trip on entry notional, exit fee on the
    # slightly larger exit notional leaves -$0.11. Pinned, not rounded.
    assert tr["net_pnl"] == pytest.approx(75 - 37.5 - 37.6125)


def test_be_ratchet_not_active_same_bar():
    # +1R touched and price falls to 100.1 in the SAME bar: old stop 98
    # governs that bar (pessimistic), so no exit; BE applies next bar.
    df = bars(overrides={1: (100, 102.1, 100.1, 100.5),
                         2: (100.5, 100.6, 100.4, 100.5),
                         3: (100.5, 100.6, 100.2, 100.4)})
    res = run(df, decisions((0, 1)))
    tr = res.trades.iloc[0]
    assert tr["exit_time"] == T0 + pd.Timedelta(hours=3)
    assert tr["exit_price"] == pytest.approx(100.30)


def test_trail_2atr_after_plus_2r_ratchets_up_only():
    df = bars(overrides={1: (100, 104.2, 100.0, 104),  # +2R, extreme 104.2
                         2: (104, 105.0, 103.0, 104.5),  # extreme 105 -> stop 103
                         3: (104, 104.2, 102.9, 103.5)})  # trail stop 103 hit
    res = run(df, decisions((0, 1)), atr=1.0)
    tr = res.trades.iloc[0]
    assert tr["exit_reason"] == "stop_trail"
    assert tr["exit_price"] == pytest.approx(105.0 - 2 * 1.0)
    assert tr["gross_pnl"] == pytest.approx(250 * 3.0)


# ----------------------------------------------------------------- pyramid
def test_pyramid_winners_only_at_decisions_cap_75():
    ov = {}
    for h in range(0, 6):
        ov[h] = (100 + h * 0.5, 100.4 + h * 0.5, 99.6 + h * 0.5, 100 + h * 0.5)
    ov[5] = (102.5, 102.9, 102.1, 102.5)     # mark at +6h decision: +1.25R
    for h in range(6, 12):
        ov[h] = (102.5 + (h - 6) * 0.4, 103.4 + (h - 6) * 0.4,
                 102.1 + (h - 6) * 0.4, 102.9 + (h - 6) * 0.4)
    ov[11] = (104.5, 105.0, 104.1, 104.5)    # mark at +12h: +2.25R
    ov[12] = (104.5, 104.9, 104.1, 104.5)    # tranche 3 fills at this open
    ov[13] = (104, 104.2, 102.9, 103.2)      # trail stop 105-2=103 hit
    res = run(bars(overrides=ov), decisions((0, 1)), atr=1.0)
    tr = res.trades.iloc[0]
    q1, q2 = 250.0, 25_000 / 102.5
    # third add is trimmed by the 75% marked-exposure cap (net of fee):
    # cash before add3 = 100k - 25k - 37.5 (entry) - 25k - 37.5 (add2)
    eq_mark = 49_925 + (q1 + q2) * 104.5
    room = (0.75 * eq_mark - (q1 + q2) * 104.5) / (1 + 0.75 * 0.0015)
    q3 = min(25_000.0, room) / 104.5
    assert room < 25_000  # cap genuinely binds in this scenario
    assert tr["tranches"] == 3
    assert tr["qty"] == pytest.approx(q1 + q2 + q3)
    gross = q1 * 3 + q2 * (103 - 102.5) + q3 * (103 - 104.5)
    assert tr["gross_pnl"] == pytest.approx(gross)
    # exposure at third add: 75k notional = 75% cap, never above
    assert res.stats["max_exposure_frac"] <= 0.75 + 1e-9


def test_no_pyramid_to_loser():
    ov = {h: (99.0, 99.4, 98.6, 99.0) for h in range(1, 30)}
    ov[30] = (99, 99.4, 97.5, 98)            # eventual stop-out
    res = run(bars(overrides=ov), decisions((0, 1)))
    assert res.trades.iloc[0]["tranches"] == 1


# -------------------------------------------------------------------- stale
def test_stale_exit_96h_under_half_r():
    ov = {h: (100.4, 100.8, 100.0, 100.4) for h in range(1, 120)}
    res = run(bars(overrides=ov), decisions((0, 1)))
    tr = res.trades.iloc[0]
    assert tr["exit_reason"] == "stale"
    assert tr["hold_hours"] == pytest.approx(96.0)
    assert tr["exit_price"] == pytest.approx(100.4)   # next open after check


def test_no_stale_exit_if_above_half_r():
    ov = {h: (102.5, 102.9, 102.1, 102.5) for h in range(1, 130)}
    ov[120] = (102.5, 102.9, 100.2, 100.5)   # BE stop (100.30) eventually
    res = run(bars(overrides=ov), decisions((0, 1)))
    assert res.trades.iloc[0]["exit_reason"] == "stop_be"


# ------------------------------------------------------- cooldown / breaker
def test_cooldown_same_side_12h_opposite_allowed():
    df = bars(overrides={1: (100, 100.4, 97.5, 98),      # long stop-out h1
                         7: (98, 98.4, 97.6, 98),
                         13: (98, 100.5, 97.6, 100)})    # short stop 98*1.02
    res = run(df, decisions((0, 1), (6, 1), (6, -1)))
    assert res.blocked.get("cooldown", 0) == 1
    assert len(res.trades) == 2
    assert res.trades.iloc[1]["side"] == -1


def test_circuit_breaker_3_stopouts_72h_pause_24h():
    ov = {1: (100, 100.4, 97.5, 98),          # L stop-out h1
          7: (100, 102.5, 99.6, 102),         # S (entry h6 @100) stop h7
          19: (100, 100.4, 97.5, 98),         # L (entry h18) stop h19 -> 3rd
          49: (100, 100.4, 97.5, 98)}         # L entry h48 stop h49
    df = bars(overrides=ov)
    res = run(df, decisions((0, 1), (6, -1), (18, 1), (24, -1), (48, 1)))
    assert res.blocked.get("circuit_breaker", 0) == 1   # the h24 short
    assert len(res.trades) == 4                          # h48 long allowed


def test_monthly_round_trip_hard_cap():
    cfg = Book6Config(rt_hard_cap_month=1, force_close_end=True)
    df = bars(n=24 * 40, overrides={1: (100, 102.1, 99.5, 102),
                                    2: (101, 101.2, 100.2, 100.5)})
    # Jan 5 entry, Jan 20 signal (blocked: cap), Feb 2 signal (allowed)
    dec = decisions((0, 1), (24 * 15, 1), (24 * 28, 1))
    res = bt.run_backtest(df, dec, cfg, aux=aux_for(dec))
    assert res.blocked.get("rt_cap", 0) == 1
    assert len(res.trades) == 2
    assert res.stats["rt_per_month"]["2026-01"] == 1


# ------------------------------------------------------------ blocked paths
def test_blocked_gap_and_missing_sigma_and_in_position():
    df = bars(overrides={1: (100, 102.1, 99.5, 102),
                         2: (101, 101.2, 100.2, 100.5)})
    df.loc[T0 + pd.Timedelta(hours=12),
           ["open", "high", "low", "close"]] = np.nan
    df.loc[T0 + pd.Timedelta(hours=12), "is_gap"] = True
    dec = decisions((0, 1), (12, 1), (18, 1))
    aux = aux_for(dec)
    aux.loc[dec.index[2], "sigma24_har"] = np.nan
    res = bt.run_backtest(df, dec, Book6Config(), aux=aux)
    assert res.blocked.get("gap", 0) == 1
    assert res.blocked.get("no_sigma", 0) == 1
    assert len(res.trades) == 1


def test_signal_while_in_position_ignored_no_flip():
    ov = {h: (101.0, 101.4, 100.6, 101.0) for h in range(1, 40)}
    ov[40] = (101, 101.4, 100.2, 100.5)
    res = run(bars(overrides=ov), decisions((0, 1), (6, -1), (12, 1)))
    assert res.blocked.get("in_position", 0) == 2
    assert len(res.trades) == 1 and res.trades.iloc[0]["side"] == 1


def test_shorts_disabled_config():
    cfg = Book6Config(allow_shorts=False)
    res = run(bars(), decisions((0, -1)), cfg=cfg)
    assert len(res.trades) == 0
    assert res.blocked.get("shorts_off", 0) == 1


# ------------------------------------------------------------- accounting
def test_equity_identity_two_ways_and_fee_stress():
    ov = {1: (100, 102.1, 99.5, 102), 2: (101, 101.2, 100.2, 100.5),
          25: (100, 100.4, 97.5, 98)}
    df = bars(overrides=ov)
    dec = decisions((0, 1), (24, 1))
    res = bt.run_backtest(df, dec, Book6Config(), aux=aux_for(dec))
    # way 1: stats; way 2: sum of trade nets; way 3: rebuild cash from fills
    assert res.stats["final_equity"] == pytest.approx(
        100_000 + res.trades["net_pnl"].sum())
    cash = 100_000.0
    for _, f in res.fills.iterrows():
        cash += -f["qty_signed"] * f["price"] - f["fee"]
    assert cash == pytest.approx(res.stats["final_equity"])
    # fee stress: c=0.003 doubles the first trade's fees exactly and
    # leaves its gross unchanged (later sizing compounds off equity,
    # so totals are not exactly 2x — pinned per-trade instead)
    res2 = bt.run_backtest(df, dec, Book6Config(fee=0.003), aux=aux_for(dec))
    assert res2.trades.iloc[0]["fees"] == pytest.approx(
        2 * res.trades.iloc[0]["fees"])
    assert res2.trades.iloc[0]["gross_pnl"] == pytest.approx(
        res.trades.iloc[0]["gross_pnl"])


def test_open_position_marked_not_force_closed_by_default():
    ov = {h: (101.0, 101.4, 100.6, 101.0) for h in range(1, 50)}
    res = run(bars(n=50, overrides=ov), decisions((0, 1)))
    assert len(res.trades) == 0
    assert res.open_position is not None
    # mark: 100k - 37.5 fee + 250*(101-100)
    assert res.equity.iloc[-1] == pytest.approx(100_000 - 37.5 + 250.0)


def test_candidate_trade_single_outcome_for_meta_label():
    df = bars(overrides={1: (100, 102.1, 99.5, 102),
                         2: (101, 101.2, 100.2, 100.5)})
    out = bt.candidate_trade(df, T0, 1, Book6Config(),
                             sigma24_har=0.01, atr=1.0)
    assert out["net_pnl"] == pytest.approx(-0.1125)
    assert out["win"] == 0
    assert bt.candidate_trade(df, T0, 0, Book6Config(),
                              sigma24_har=0.01, atr=1.0) is None


def test_aux_computed_causally_when_not_supplied():
    # 900 bars of history before the decision, tiny range -> R floor binds
    t = pd.date_range(T0 - pd.Timedelta(hours=900), periods=1000, freq="h")
    df = pd.DataFrame({"open": 100.0, "high": 100.1, "low": 99.9,
                       "close": 100.0, "volume": 1.0, "is_gap": False},
                      index=t)
    df.loc[T0 + pd.Timedelta(hours=1), "low"] = 97.5
    res = bt.run_backtest(df, decisions((0, 1)), Book6Config())
    assert res.trades.iloc[0]["r_frac"] == pytest.approx(0.02)

"""Kass's SELL-closes-both design (2026-12-11, lab-only).

BUY = open/add long, SHORT = open/add short, SELL = full close of
whichever position is open (long OR short), HOLD = the stay-or-go
gate. Flag default OFF: a default TradingEnv is production, where
SELL while short is a dead no-op and covering requires BUY.
"""
import inspect, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from environment.trading_env import TradingEnv
from features.technical_indicators import add_features
from trading.broker import PaperBroker

def _df(n=800):
    idx = pd.date_range("2026-01-01", periods=n, freq="1h")
    rng = np.random.default_rng(7)
    close = 100.0*np.exp(np.cumsum(rng.normal(0, 0.002, n)))
    df = pd.DataFrame({"open": close, "high": close*1.001,
                       "low": close*0.999, "close": close,
                       "volume": np.full(n, 100.0)}, index=idx)
    return add_features(df).dropna()

def _env(df, tmp_path, name, **kw):
    broker = PaperBroker(tmp_path/f"{name}.db", starting_balance=100_000,
                         max_position_pct=0.25, stop_loss_pct=0.05)
    return TradingEnv(df, np.full(len(df), 0.6), broker, **kw)

def test_default_off_is_production():
    sig = inspect.signature(TradingEnv.__init__)
    assert sig.parameters["sell_closes_both"].default is False

def test_production_sell_while_short_is_dead(tmp_path):
    df = _df(); env = _env(df, tmp_path, "p")
    env.reset(seed=0, options={"start": 100})
    env.step(3)  # short
    assert env.broker.btc < 0
    short_qty = env.broker.btc
    env.step(2)  # SELL: production no-op while short
    assert env.broker.btc == short_qty

def test_sell_closes_short_fully(tmp_path):
    df = _df(); env = _env(df, tmp_path, "a", sell_closes_both=True)
    env.reset(seed=0, options={"start": 100})
    env.step(3); env.step(3)  # add: bigger short, still one SELL exit
    assert env.broker.btc < 0
    env.step(2)
    assert env.broker.btc == 0.0
    assert env._round_trips == 1

def test_sell_closes_long_fully(tmp_path):
    df = _df(); env = _env(df, tmp_path, "b", sell_closes_both=True)
    env.reset(seed=0, options={"start": 100})
    env.step(1); env.step(1)
    assert env.broker.btc > 0
    env.step(2)
    assert env.broker.btc == 0.0
    assert env._round_trips == 1

def test_buy_while_short_is_noop_not_cover(tmp_path):
    df = _df(); env = _env(df, tmp_path, "c", sell_closes_both=True)
    env.reset(seed=0, options={"start": 100})
    env.step(3)
    q = env.broker.btc; cash = env.broker.cash
    env.step(1)  # BUY must NOT cover under Kass's design
    assert env.broker.btc == q and env.broker.cash == cash

def test_short_while_long_is_noop_not_close(tmp_path):
    df = _df(); env = _env(df, tmp_path, "d", sell_closes_both=True)
    env.reset(seed=0, options={"start": 100})
    env.step(1)
    q = env.broker.btc; cash = env.broker.cash
    env.step(3)
    assert env.broker.btc == q and env.broker.cash == cash

def test_sell_while_flat_noop_and_hold_noop(tmp_path):
    df = _df(); env = _env(df, tmp_path, "e", sell_closes_both=True)
    env.reset(seed=0, options={"start": 100})
    env.step(2); env.step(0)
    assert env.broker.btc == 0.0 and env.broker.cash == 100_000

def test_adds_still_tranche_capped(tmp_path):
    df = _df(); env = _env(df, tmp_path, "f", sell_closes_both=True)
    env.reset(seed=0, options={"start": 100})
    for _ in range(6):
        env.step(1)
    price = float(df.iloc[env._cursor]["close"])
    assert env.broker.btc * price <= 0.76 * env.broker.equity(price)

def test_sell_closes_both_next_open_fill(tmp_path):
    df = _df()
    env = _env(df, tmp_path, "g", sell_closes_both=True,
               fill_mode="next_open")
    env.reset(seed=0, options={"start": 100})
    env.step(3)
    assert env.broker.btc < 0
    env.step(2)
    assert env.broker.btc == 0.0

def test_default_parity_scripted(tmp_path):
    # Flag explicitly False == default, step for step.
    df = _df(); outs = []
    for name, kw in [("h", {}), ("i", {"sell_closes_both": False})]:
        env = _env(df, tmp_path, name, **kw)
        obs, _ = env.reset(seed=0, options={"start": 200})
        rs = []
        for a in [1,0,0,3,0,2,0,1,0,0,3,0]*2:
            obs, r, done, _, _ = env.step(a); rs.append(r)
        outs.append((obs.copy(), rs, env.broker.btc, env.broker.cash))
    assert np.array_equal(outs[0][0], outs[1][0])
    assert outs[0][1:] == outs[1][1:]

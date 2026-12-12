"""Lab-only scale diagnostic flags (2026-12-11): reward_clip,
obs_scale_p_up, obs_scale_unrealized -- all default to production
values, so a default TradingEnv is byte-identical to before."""
import inspect, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from environment.trading_env import TradingEnv
from features.technical_indicators import add_features
from trading.broker import PaperBroker

def _df(n=800, jump_at=None, jump=0.0):
    idx = pd.date_range("2026-01-01", periods=n, freq="1h")
    rng = np.random.default_rng(7)
    close = 100.0*np.exp(np.cumsum(rng.normal(0, 0.002, n)))
    df = pd.DataFrame({"open": close, "high": close*1.001,
                       "low": close*0.999, "close": close,
                       "volume": np.full(n, 100.0)}, index=idx)
    df = add_features(df).dropna()
    if jump_at is not None:
        for c in ("open", "high", "low", "close"):
            df.iloc[jump_at:, df.columns.get_loc(c)] *= (1+jump)
    return df

def _env(df, tmp_path, name, **kw):
    broker = PaperBroker(tmp_path/f"{name}.db", starting_balance=100_000,
                         max_position_pct=0.25, stop_loss_pct=0.05)
    return TradingEnv(df, np.full(len(df), 0.6), broker, **kw)

def test_defaults_are_production():
    sig = inspect.signature(TradingEnv.__init__)
    assert sig.parameters["reward_clip"].default == 1.0
    assert sig.parameters["obs_scale_p_up"].default == 1.0
    assert sig.parameters["obs_scale_unrealized"].default == 1.0

def test_p_up_obs_scale(tmp_path):
    df = _df()
    base, _ = _env(df, tmp_path, "a").reset(seed=0, options={"start": 100})
    scaled, _ = _env(df, tmp_path, "b", obs_scale_p_up=3.0).reset(
        seed=0, options={"start": 100})
    # p_up obs dim is index 21 (after 21 features); 0.6 -> centered 0.2
    assert base[21] == np.float32(0.2)
    assert scaled[21] == np.float32(0.6)
    assert np.allclose(np.delete(base, 21), np.delete(scaled, 21))

def test_unrealized_obs_scale(tmp_path):
    df = _df()
    env = _env(df, tmp_path, "c", obs_scale_unrealized=20.0)
    env.reset(seed=0, options={"start": 100})
    env.step(1)  # buy
    # move price +1% in broker terms via a later row state read
    env.broker.entry_price = float(df.iloc[env._cursor]["close"]) / 1.01
    obs = env._state(env._cursor)
    assert obs[-1] == np.float32(np.clip(20*0.01, -1, 1))

def test_reward_clip_raises_ceiling(tmp_path):
    # +8% jump while long: dense step_r >> 1; default clips to 1,
    # reward_clip=5 lets it through (minus nothing else mid-episode).
    df = _df(jump_at=105, jump=0.08)
    rewards = {}
    for name, kw in [("d", {}), ("e", {"reward_clip": 5.0})]:
        env = _env(df, tmp_path, name, **kw)
        env.reset(seed=0, options={"start": 100})
        for a in [1, 0, 0, 0, 0, 0]:  # buy, then jump candle marks
            _, r, done, _, _ = env.step(a)
        rewards[name] = r
    assert rewards["d"] == 1.0
    assert rewards["e"] > 1.5

def test_default_parity_scripted(tmp_path):
    df = _df()
    outs = []
    for name, kw in [("f", {}), ("g", {"reward_clip": 1.0,
                                       "obs_scale_p_up": 1.0,
                                       "obs_scale_unrealized": 1.0})]:
        env = _env(df, tmp_path, name, **kw)
        obs, _ = env.reset(seed=0, options={"start": 200})
        rs = []
        for a in [1,0,0,3,0,2,0,1,0,0,3,0]*2:
            obs, r, done, _, _ = env.step(a); rs.append(r)
        outs.append((obs.copy(), rs))
    assert np.array_equal(outs[0][0], outs[1][0])
    assert outs[0][1] == outs[1][1]

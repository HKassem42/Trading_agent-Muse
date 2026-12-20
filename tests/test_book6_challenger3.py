"""Batch-3 pure helpers + fast simulator exactness vs real backtester."""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from book6 import backtester as bt  # noqa: E402
from book6.challenger3 import (Sim, config_hash, crown_posterior,  # noqa: E402
                               sig_frame, trade_stats)
import book6.challenger3 as c3  # noqa: E402
from book6.config import Book6Config  # noqa: E402


def test_crown_posterior_shrinks():
    small = crown_posterior([1.0] * 4)
    big = crown_posterior([1.0] * 400)
    assert 0.5 < small["p_positive"] < big["p_positive"] <= 1.0
    assert crown_posterior([])["p_positive"] is None


def test_trade_stats_concentration():
    s = trade_stats([10.0, -1.0, -1.0, -1.0])
    assert s["n"] == 4 and abs(s["total_r"] - 7.0) < 1e-12
    assert s["top_share"] > 1.0 and s["ex_top3_total_r"] == -1.0


def test_config_hash_stable():
    assert config_hash({"a": 1}) == config_hash({"a": 1})
    assert config_hash({"a": 1}) != config_hash({"a": 2})


def test_sim_matches_real_backtester_synthetic():
    rng = np.random.default_rng(7)
    n = 24 * 120
    idx = pd.date_range("2020-01-01", periods=n, freq="1h")
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.004, n)))
    bars = pd.DataFrame({
        "open": close, "close": close * (1 + rng.normal(0, 0.001, n)),
        "high": close * 1.004, "low": close * 0.996,
        "volume": 1.0, "is_gap": False}, index=idx)
    bars["high"] = bars[["open", "close", "high"]].max(axis=1)
    bars["low"] = bars[["open", "close", "low"]].min(axis=1)
    c3.G["bar_pos"] = {t: i for i, t in enumerate(idx)}
    times = idx[::37][:40]
    sides = rng.choice([1, -1], size=len(times))
    cfg = replace(Book6Config(), force_close_end=True)
    sig = sig_frame(times, sides, np.full(len(times), 0.03),
                    np.full(len(times), 1.5), size_frac=1.0)
    sim_trades, _ = Sim(bars, cfg).run(sig)
    dec = pd.DataFrame({"side": sides}, index=times)
    aux = pd.DataFrame({"sigma24_har": 0.03, "atr": 0.75}, index=times)
    real = bt.run_backtest(bars, dec, cfg, aux=aux)
    assert len(sim_trades) == len(real.trades)
    assert np.max(np.abs(sim_trades["r_multiple"].to_numpy()
                         - real.trades["r_multiple"].to_numpy())) < 1e-9

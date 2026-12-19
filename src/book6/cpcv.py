"""Book #6 validation harness: CPCV, trial ledger, null/stress/plateau.

CPCV (López de Prado): 12 contiguous groups, test k=2 at a time ->
C(12,2)=66 purged splits; the splits reassemble into
C(11,1)=11 backtest paths, each covering every group exactly once
(the 1-factorization of K12). We judge the distribution of paths,
never one lucky path.

Purge/embargo are in 6h decision bars: purge=20 bars before each test
block are removed from train (a trade entered there can still be open
— max hold 96h = 16 bars + entry lag — when the test block starts);
embargo=28 bars after each test block are removed (serial correlation
guard). Both are parameters, plateau-testable, but the defaults are
the design's.

Trial ledger: every fit/evaluation in this family is recorded with an
auto-increment id and config hash; hard stop at 150 trials. The count
feeds the deflated Sharpe — selection without counting is how luck
gets crowned.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

_NORM = NormalDist()


@dataclass
class Split:
    test_groups: tuple
    train_idx: np.ndarray
    test_idx: np.ndarray


def make_groups(n: int, n_groups: int = 12) -> list[np.ndarray]:
    """Contiguous groups covering range(n), sizes differing by <=1."""
    edges = np.linspace(0, n, n_groups + 1).round().astype(int)
    return [np.arange(edges[i], edges[i + 1]) for i in range(n_groups)]


def cpcv_splits(n: int, n_groups: int = 12, k: int = 2,
                purge: int = 20, embargo: int = 28) -> list[Split]:
    groups = make_groups(n, n_groups)
    splits = []
    for combo in itertools.combinations(range(n_groups), k):
        test_idx = np.concatenate([groups[g] for g in combo])
        banned = set(test_idx.tolist())
        for g in combo:
            lo, hi = groups[g][0], groups[g][-1] + 1
            banned.update(range(max(0, lo - purge), lo))       # purge
            banned.update(range(hi, min(n, hi + embargo)))     # embargo
        train_idx = np.array([i for i in range(n) if i not in banned])
        splits.append(Split(combo, train_idx, test_idx))
    return splits


def cpcv_paths(n_groups: int = 12, k: int = 2) -> list[list[int]]:
    """11 paths for (12,2): each path is 6 splits partitioning all 12
    groups; across paths every one of the 66 splits is used once.
    Round-robin tournament 1-factorization of K_n (n even, k=2)."""
    if k != 2 or n_groups % 2:
        raise ValueError("path construction implemented for even n_groups, k=2")
    combos = list(itertools.combinations(range(n_groups), 2))
    index_of = {c: i for i, c in enumerate(combos)}
    players = list(range(n_groups))
    paths = []
    for _ in range(n_groups - 1):
        path = []
        for i in range(n_groups // 2):
            a, b = players[i], players[n_groups - 1 - i]
            path.append(index_of[(min(a, b), max(a, b))])
        paths.append(path)
        players = [players[0]] + [players[-1]] + players[1:-1]
    return paths


def assemble_path_returns(splits: list[Split], paths: list[list[int]],
                          per_split: list[pd.Series], n: int) -> list[pd.Series]:
    """per_split[i] = test-sample returns (indexed by sample position)
    from split i. Returns one complete length-n series per path."""
    out = []
    for path in paths:
        series = pd.Series(np.nan, index=range(n), dtype=float)
        for si in path:
            s = per_split[si]
            series.loc[s.index] = s.to_numpy(float)
        out.append(series)
    return out


def path_metrics(returns: pd.Series, bars_per_year: int = 1460) -> dict:
    """1460 = 4 decisions/day * 365. Sharpe of per-bar returns."""
    r = returns.dropna().to_numpy(float)
    if len(r) == 0:
        return {"total_return": None, "sharpe": None, "max_drawdown": None}
    equity = np.cumprod(1 + r)
    dd = float((equity / np.maximum.accumulate(equity) - 1).min())
    sd = r.std(ddof=1) if len(r) > 1 else 0.0
    sharpe = float(r.mean() / sd * math.sqrt(bars_per_year)) if sd > 0 else 0.0
    return {"total_return": float(equity[-1] - 1), "sharpe": sharpe,
            "max_drawdown": dd, "n_bars": int(len(r))}


# -------------------------------------------------------------- trial ledger
class TrialBudgetExceeded(RuntimeError):
    pass


class TrialLedger:
    """Append-only JSON ledger; ids auto-increment from 1."""

    def __init__(self, path, max_trials: int = 150):
        self.path = Path(path)
        self.max_trials = max_trials

    def entries(self) -> list[dict]:
        if not self.path.exists():
            return []
        return json.loads(self.path.read_text())

    def count(self) -> int:
        return len(self.entries())

    def record(self, description: str, config: dict,
               metrics: dict | None = None) -> int:
        entries = self.entries()
        if len(entries) >= self.max_trials:
            raise TrialBudgetExceeded(
                f"trial budget exhausted: {len(entries)}/{self.max_trials} "
                f"— design family hard stop, see design report")
        canonical = json.dumps(config, sort_keys=True, default=str)
        entry = {
            "trial_id": len(entries) + 1,
            "ts_utc": datetime.now(timezone.utc).isoformat(),
            "description": description,
            "config": config,
            "config_hash": hashlib.sha256(canonical.encode()).hexdigest()[:16],
            "metrics": metrics or {},
        }
        entries.append(entry)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(entries, indent=1))
        os.replace(tmp, self.path)
        return entry["trial_id"]


# ------------------------------------------------------------ gauntlet tools
def shuffled_null(signals: pd.DataFrame, run_fn, observed: float,
                  n: int = 200, seed: int = 0) -> dict:
    """Permute the side column across decision rows (preserving the
    count and long/short mix, destroying timing) and rerun. p-value
    uses the (1 + #{null >= observed}) / (n + 1) convention."""
    rng = np.random.default_rng(seed)
    sides = signals["side"].to_numpy()
    null = []
    for _ in range(n):
        shuffled = signals.copy()
        shuffled["side"] = rng.permutation(sides)
        null.append(float(run_fn(shuffled)))
    null_arr = np.asarray(null)
    return {"null": null, "observed": float(observed), "n": n,
            "p_value": float((1 + int((null_arr >= observed).sum())) / (n + 1)),
            "null_mean": float(null_arr.mean()),
            "null_p95": float(np.percentile(null_arr, 95))}


def cost_stress(run_fn, fees=(0.0015, 0.002, 0.003)) -> dict:
    """run_fn(fee) -> metric. Design stress point: 0.20%/side."""
    return {float(f): float(run_fn(float(f))) for f in fees}


def plateau(run_fn, base_params: dict, frac: float = 0.20) -> dict:
    """One-at-a-time +/-frac parameter perturbation. plateau_score =
    share of neighbors retaining >= 50% of the base metric (when base
    is positive; otherwise share >= base). A spike that only works at
    the exact chosen parameters scores near 0."""
    base = float(run_fn(dict(base_params)))
    rows = []
    for param, value in base_params.items():
        for factor in (1 - frac, 1 + frac):
            params = dict(base_params)
            params[param] = value * factor
            rows.append({"param": param, "factor": factor,
                         "value": params[param],
                         "metric": float(run_fn(params))})
    if base > 0:
        score = np.mean([r["metric"] >= 0.5 * base for r in rows])
    else:
        score = np.mean([r["metric"] >= base for r in rows])
    return {"base": base, "rows": rows, "plateau_score": float(score)}


def deflated_sharpe(sr: float, n_obs: int, n_trials: int,
                    sr_var: float, skew: float = 0.0,
                    kurtosis: float = 3.0) -> float:
    """Bailey & López de Prado deflated Sharpe ratio: P(true SR > 0)
    after accounting for selection across n_trials whose Sharpe
    estimates have variance sr_var. sr is per-observation."""
    if n_trials <= 1:
        sr0 = 0.0
    else:
        gamma = 0.5772156649  # Euler-Mascheroni
        sr0 = math.sqrt(sr_var) * (
            (1 - gamma) * _NORM.inv_cdf(1 - 1 / n_trials)
            + gamma * _NORM.inv_cdf(1 - 1 / (n_trials * math.e)))
    denom = math.sqrt(max(1 - skew * sr + (kurtosis - 1) / 4 * sr ** 2, 1e-12))
    return float(_NORM.cdf((sr - sr0) * math.sqrt(n_obs - 1) / denom))

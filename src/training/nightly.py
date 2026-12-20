"""Nightly retrain: the learning loop. Runs at 00:00 ET via cron.

1. Pull fresh BTC-USD data, rebuild features.
2. Train stacker challenger; walk-forward score.
3. Warm-start PPO from champion weights; train challenger.
4. Evaluate champion vs challenger PPO on a time holdout (deterministic
   episodes, mean +/-1 reward). Grade the winner -- but see the
   PROMOTION LOCK below: grading no longer installs.
5. Log the named run to the training registry.

PROMOTION LOCK (Kass directive, 2026-10-25; crowning delegated to
Muse 2026-11-12, reaffirmed 2026-12-16): grading never installs by
itself. A passing verdict is recorded as PENDING MUSE RULING
(registry flag + lab note) and the champion files are NOT touched
until Muse rules under the delegated standard (stacker: exam win +
sane precision/WF anatomy; PPO: full gate) and records the ruling
on the run (metrics.pending_decision). Crowning is Muse's call,
never pending Kass approval; LIVE-SEAT changes remain Kass's.
Installs happen only on a run with the lock lifted
(TAM_PROMOTION_LOCK=0) after a crown ruling.

Usage: python -m src.training.nightly
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from data.market_data import fetch_klines
from environment.trading_env import TradingEnv
from features.technical_indicators import FEATURE_COLUMNS, feature_matrix, make_supervised
from models import stacker
from trading.broker import PaperBroker

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"
DATA = ROOT / "data"


def registry_db() -> Path:
    p = DATA / "training.db"
    p.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(p) as con:
        con.execute(
            """CREATE TABLE IF NOT EXISTS runs(
                id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL,
                kind TEXT NOT NULL, metrics TEXT NOT NULL, promoted INTEGER NOT NULL)"""
        )
    return p


def log_run(kind: str, metrics: dict, promoted: bool) -> None:
    with sqlite3.connect(registry_db()) as con:
        con.execute(
            "INSERT INTO runs(ts,kind,metrics,promoted) VALUES (?,?,?,?)",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"),
             kind, json.dumps(metrics), int(promoted)),
        )


def _file_sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


# -- deep-run stacker re-grade skip (resume fix, 2026-11-04) --------
#
# Runs 93/94/95 are one deep run's stacker challenger graded and
# registered THREE times: the Nov 1 weekly deep train kept dying
# during the PPO phase, and every relaunch re-ran this whole
# pipeline from the top, stacker included. Their identity as
# duplicates is not identical metrics (each relaunch re-fetched a
# slightly shifted frame) -- it is the same deep run: same date-based
# run_id, same champion stacker file, deep mode. Stacker rows a
# deep run registers therefore carry that identity (deep /
# deep_run_id / champion_stacker_sha256 in their metrics), and a
# later attempt of the same deep run finds the row here and skips
# re-grading / re-registering. Nightly rows carry no deep tag and
# never match; a different night or a different champion stacker
# never matches either.

def find_registered_deep_stacker(run_id: str,
                                 champion_stacker_sha256) -> dict | None:
    """The metrics of a stacker challenger already graded and
    registered by THIS deep run (same run id, same champion stacker
    bytes), or None."""
    if not champion_stacker_sha256:
        return None
    with sqlite3.connect(registry_db()) as con:
        rows = con.execute(
            "SELECT metrics FROM runs WHERE kind='stacker' ORDER BY id"
        ).fetchall()
    for (raw,) in rows:
        try:
            metrics = json.loads(raw)
        except Exception:
            continue
        if (metrics.get("deep") is True
                and metrics.get("deep_run_id") == run_id
                and metrics.get("champion_stacker_sha256")
                == champion_stacker_sha256):
            return metrics
    return None


def deep_stacker_skip(deep: bool, run_id: str,
                      champion_stacker_sha256) -> dict | None:
    """The skip decision: only a deep run may skip, and only when
    its own earlier attempt already registered the stacker."""
    if not deep:
        return None
    return find_registered_deep_stacker(run_id, champion_stacker_sha256)


# -- nightly-run stacker re-grade skip (resume port, 2026-11-17) ---
#
# The nightly path had the deep run's original disease in a milder
# form: the stacker skip above keyed only on deep identity, so when
# the midnight retrain was killed during its PPO phase (runtime
# restarts, 2026-11-14 / 2026-11-16 / 2026-11-17) there was no safe
# relaunch -- re-running the pipeline re-graded and re-registered
# the stacker challenger (run 129 is exactly that duplicate, from
# an interrupted re-run, superseded by run 130). Nightly stacker
# rows therefore carry the same style of identity (nightly /
# nightly_run_id / champion_stacker_sha256), and a relaunched
# nightly run finds its own row and skips to the PPO phase. The
# two identities never cross-match: a deep row has no nightly tag,
# a nightly row is never deep -- which matters on Sundays, when
# the nightly run and the deep train share a UTC date and must not
# suppress each other's grading. Kass's order, 2026-11-17: port
# the deep-train resume machinery to the nightly run.

def find_registered_nightly_stacker(run_id: str,
                                    champion_stacker_sha256) -> dict | None:
    """The metrics of a stacker challenger already graded and
    registered by THIS nightly run (same run id, same champion
    stacker bytes), or None."""
    if not champion_stacker_sha256:
        return None
    with sqlite3.connect(registry_db()) as con:
        rows = con.execute(
            "SELECT metrics FROM runs WHERE kind='stacker' ORDER BY id"
        ).fetchall()
    for (raw,) in rows:
        try:
            metrics = json.loads(raw)
        except Exception:
            continue
        if (metrics.get("nightly") is True
                and metrics.get("nightly_run_id") == run_id
                and metrics.get("champion_stacker_sha256")
                == champion_stacker_sha256):
            return metrics
    return None


def nightly_stacker_skip(deep: bool, run_id: str,
                         champion_stacker_sha256) -> dict | None:
    """The skip decision: only a nightly (non-deep) run may skip,
    and only when its own earlier attempt already registered the
    stacker."""
    if deep:
        return None
    return find_registered_nightly_stacker(run_id,
                                           champion_stacker_sha256)


def vote_histogram(votes) -> dict:
    """Compact summary of a stacker run's holdout up-probability
    votes: a 20-bin histogram over [0, 1] plus n / min / max /
    median and the share of votes inside the two coin-flip bands
    (0.45-0.55, 0.48-0.52) -- the exact shape the compact training
    feed's votes block serves (src/dashboards/compact.py,
    _votes_block). ~200B as JSON, versus the raw per-candle array
    the grader computes and used to discard (Kass-approved
    grading-time vote logging, 2026-10-31). Raises on unusable
    input; grading callers must go through stacker_run_metrics,
    which guards it -- a summary failure must never fail a grade."""
    v = np.asarray(votes, dtype=float).ravel()
    if v.size == 0:
        raise ValueError("no votes to summarize")
    bins, _ = np.histogram(v, bins=20, range=(0.0, 1.0))
    return {
        "bins": [int(x) for x in bins],
        "n": int(v.size),
        "min": round(float(v.min()), 4),
        "max": round(float(v.max()), 4),
        "med": round(float(np.median(v)), 4),
        "mid": round(100.0 * float(
            np.mean((v >= 0.45) & (v <= 0.55))), 1),
        "tight": round(100.0 * float(
            np.mean((v >= 0.48) & (v <= 0.52))), 1),
    }


def paired_counts(chall_pred, champ_pred, y) -> dict:
    """McNemar paired counts for a stacker duel on one shared exam:
    b = candles only the challenger called right, c = only the
    champion, n = exam size, margin = (b-c)/n (identically the
    accuracy gap). Claude round 3 (Kass approved 2026-12-17): the
    paired margin is the number the crowning decision rests on --
    crown-night percentages across nights do not compare. Raises on
    unusable input; grading callers guard it (evidence persistence
    must never fail a grade)."""
    chall = np.asarray(chall_pred).ravel()
    champ = np.asarray(champ_pred).ravel()
    truth = np.asarray(y).ravel()
    if not (len(chall) == len(champ) == len(truth)) or len(truth) == 0:
        raise ValueError("paired counts need equal non-empty inputs")
    chall_right = chall == truth
    champ_right = champ == truth
    b = int(np.sum(chall_right & ~champ_right))
    c = int(np.sum(champ_right & ~chall_right))
    n = int(len(truth))
    return {"b": b, "c": c, "n": n, "margin": round((b - c) / n, 4)}


def bin_ledger(votes, y, bins: int = 10) -> list[list[int]]:
    """Confidence-bin ledger: per vote bin [n, n_correct, n_actual_up]
    over `bins` equal bins on [0, 1] (last bin inclusive). The call
    is up iff vote >= 0.5. This is the raw material for calibration
    and the coverage curve (Claude round 3) -- counts only, recorded
    at grading time, never reconstructed later. Raises on unusable
    input; grading callers guard it."""
    v = np.asarray(votes, dtype=float).ravel()
    truth = np.asarray(y).ravel()
    if v.size == 0 or v.size != truth.size:
        raise ValueError("bin ledger needs equal non-empty inputs")
    if np.any(~np.isfinite(v)) or v.min() < 0.0 or v.max() > 1.0:
        raise ValueError("votes outside [0, 1]")
    idx = np.minimum((v * bins).astype(int), bins - 1)
    correct = (v >= 0.5) == (truth == 1)
    out = []
    for k in range(bins):
        sel = idx == k
        out.append([int(np.sum(sel)),
                    int(np.sum(correct & sel)),
                    int(np.sum((truth == 1) & sel))])
    return out


def stacker_failed_stage(exam_pass: bool) -> str | None:
    """Which recorded clause a stacker challenger failed, structured
    at grading time (never parsed from the reason text later). The
    nightly writer's only clause is the shared-exam win; precision /
    walk-forward anatomy is Muse's crowning ruling, not a writer
    clause, so those stages are never emitted here. None = no clause
    failed (pending ruling or promoted; those flags say which)."""
    return None if exam_pass else "exam"


def ppo_failed_stage(formula_pass: bool,
                     floor_fail: str | None) -> str | None:
    """PPO counterpart: formula (aggregate + majority of windows)
    first, then the two-part floor. None = gate passed."""
    if not formula_pass:
        return "windows"
    if floor_fail is not None:
        return "floor"
    return None


CHAMP_VOTES_CAP = 6000


def export_champion_votes(df, sup: pd.DataFrame, meta: dict, model,
                          out_path: Path, sha: str | None = None,
                          cap: int = CHAMP_VOTES_CAP) -> dict | None:
    """Export the reigning stacker champion's hourly votes since its
    crowning: rows [epoch_seconds, p_up, actual_next_candle_up] for
    every supervised candle at/after meta["crowned_at"], newest
    `cap` rows. Recomputed in production (Actions already runs this
    artifact nightly) from the champion's own feature frame -- the
    safer route Kass chose 2026-12-18 instead of loading the model
    anywhere else; deterministic model + recorded candles, nothing
    backfilled by invention. No crowned_at / run_id in meta -> None
    and no file (blank-not-fake). Raises on model/frame failure;
    the caller guards it so export can never fail a retrain."""
    run_id = (meta or {}).get("run_id")
    crowned_at = (meta or {}).get("crowned_at")
    if not isinstance(run_id, int) or not crowned_at:
        return None
    crown_ts = pd.Timestamp(crowned_at)
    if crown_ts.tzinfo is None:
        crown_ts = crown_ts.tz_localize("UTC")
    # Production candle index is tz-NAIVE UTC (both adapters
    # tz_localize(None)); comparing it to the tz-aware crowned_at
    # raised TypeError every retrain and the guard swallowed it
    # (2026-12-20). Normalize the crown stamp to the index's own
    # convention: naive index = naive UTC.
    if getattr(sup.index, "tz", None) is None:
        crown_cmp = crown_ts.tz_localize(None)
    else:
        crown_cmp = crown_ts.tz_convert(sup.index.tz)
    since = sup[sup.index >= crown_cmp]
    if len(since) == 0:
        return None
    frame, _tag = champion_holdout_frame(df, since, meta)
    # Drop non-finite feature rows honestly (gap / zero-price
    # candles poison divisions) and count them -- never fabricate
    # a vote for a candle the frame cannot describe.
    finite = np.isfinite(
        frame.to_numpy(dtype=float)).all(axis=1)
    dropped = int((~finite).sum())
    since = since[finite]
    frame = frame[finite]
    if len(since) == 0:
        return None
    votes = np.asarray(model.predict_proba(frame)[:, 1], dtype=float)
    y = since["target"].astype(int).to_numpy()

    def _epoch(ts) -> int:
        # Naive stamps are UTC by production convention; never let
        # the runner's local zone shift the epoch.
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        return int(ts.timestamp())

    rows = [[_epoch(ts), round(float(p), 4), int(t)]
            for ts, p, t in zip(since.index, votes, y)]
    rows = rows[-cap:]
    payload = {"run": run_id, "sha": sha,
               "crowned_at": str(crowned_at),
               "exported_at": datetime.now(timezone.utc).isoformat(
                   timespec="seconds"),
               "dropped": dropped,
               "rows": rows}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":")) + "\n")
    tmp.replace(out_path)
    return {"run": run_id, "n": len(rows), "dropped": dropped,
            "from": rows[0][0], "to": rows[-1][0]}


def write_vote_export_status(path: Path, ok: bool, run=None,
                             n=None, dropped=None,
                             error=None) -> None:
    """Record the vote export outcome into state (2026-12-20
    repair): a guarded failure must never again be silent -- the
    only record was an unreadable Actions-log WARNING. Written on
    success AND failure; state-synced via optional_whitelist and
    surfaced in the evidence feed."""
    payload = {"ok": bool(ok), "run": run, "n": n,
               "dropped": dropped, "error": error,
               "at": datetime.now(timezone.utc).isoformat(
                   timespec="seconds")}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":")) + "\n")
    tmp.replace(path)


def stacker_run_metrics(challenger_acc, champion_acc,
                        challenger_wf_acc, precision, folds,
                        pending_approval, reason, votes=None,
                        evidence=None, failed_stage=None) -> dict:
    """The registry metrics dict for a graded stacker challenger --
    the exact fields the nightly duel has always recorded, plus,
    when the grading path computed the challenger's holdout votes,
    a "votes" summary from vote_histogram (instrumentation only,
    2026-10-31). ANY failure in the summary is logged and swallowed:
    the returned record is then the pre-2026-10-31 record verbatim,
    so vote logging can never change a grade, a verdict, or a
    promotion -- it only persists data the grader already had."""
    metrics = {"challenger_acc": challenger_acc,
               "champion_acc": champion_acc,
               "challenger_wf_acc": challenger_wf_acc,
               "precision": precision,
               "folds": folds,
               "pending_approval": pending_approval,
               "reason": reason,
               # Structured failed clause (Claude round 3 feed
               # extension, 2026-12-18): recorded at grading time,
               # None when no clause failed. Historical rows carry
               # no key at all -- readers treat absence as
               # unclassified, never parse the reason text.
               "failed_stage": failed_stage}
    if evidence is not None:
        metrics["evidence"] = evidence
    if votes is not None:
        try:
            metrics["votes"] = vote_histogram(votes)
        except Exception as e:
            print(f"WARNING: vote histogram persistence failed "
                  f"({type(e).__name__}: {e}); the run record "
                  f"carries no votes summary and grading is "
                  f"unaffected", flush=True)
    return metrics


def crossfit_p_up(X: pd.DataFrame, y: pd.Series, folds: int = 4,
                  pipeline_factory=None) -> np.ndarray:
    """Out-of-fold stacker votes for the training frame.

    PPO trains on one of the 16 observation dims being the stacker's P(up).
    A stacker predicting on rows it was fit on produces systematically
    sharper votes than the out-of-sample votes the duel and the live loop
    produce (~0.50 coin flip) -- a train/serve distribution mismatch that
    teaches the brain to trust the stacker more than it should (audit
    2026-10-20). Here each vote comes from a pipeline fit ONLY on earlier
    data (time-series expanding windows, no future leakage). The leading
    segment (no past to fit on) gets the neutral 0.5.
    """
    from sklearn.model_selection import TimeSeriesSplit

    factory = pipeline_factory or stacker.build_pipeline
    p_up = np.full(len(X), 0.5)
    tss = TimeSeriesSplit(n_splits=folds)
    for tr_idx, te_idx in tss.split(X):
        pipe = factory(random_state=42)
        pipe.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        p_up[te_idx] = pipe.predict_proba(X.iloc[te_idx])[:, 1]
    return p_up


def train_ha_challenger(Htr: pd.DataFrame, ytr: pd.Series,
                        out_path: Path) -> dict:
    """The nightly stacker challenger since 2026-11-05 (Kass's
    Pick #11 line, crowned Lab Stacker Champion #6): the flat Pick
    recipe (models.muse_pick.build_pick_pipeline) fitted on the
    10-value Heikin-Ashi candle matrix. Walk-forward scored with
    the stacker module's TimeSeriesSplit convention and the Pick
    factory, so the recorded WF means the same thing as before.
    Mirrors stacker.train_and_save's contract."""
    from models.muse_pick import build_pick_pipeline
    score = stacker.walk_forward_score(
        Htr, ytr, pipeline_factory=build_pick_pipeline)
    pipe = build_pick_pipeline(42)
    pipe.fit(Htr, ytr)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, out_path)
    score["model_path"] = str(out_path)
    return score


# Test-clock action order (Kass, 2026-12-11): the Training Lab shows
# the same 24-hour decision clock as the Master desk, but for each
# model's grading exam. Hours are Detroit wall-clock hours; each hour
# row is [hold, buy, sell, short, cover]. "Cover" follows the Master
# clock's naming: a BUY pressed while short (or, under Kass's
# sell-closes-both design, a SELL pressed while short) counts as a
# cover, not as a buy/sell -- so the clock shows whether the brain
# ever actually exits a short, the exact wall Kass spotted.
TEST_CLOCK_ACTIONS = ("hold", "buy", "sell", "short", "cover")


def _detroit_hour(ts) -> int:
    """Detroit wall-clock hour (0..23) of a decision-candle timestamp.
    Naive stamps are UTC (the feed convention everywhere else)."""
    from zoneinfo import ZoneInfo

    dt = pd.Timestamp(ts)
    if dt.tzinfo is None:
        dt = dt.tz_localize("UTC")
    return int(dt.tz_convert(ZoneInfo("America/Detroit")).hour)


def _clock_action(action: int, btc_before: float,
                  sell_closes_both: bool) -> str:
    """The clock's name for one pressed button, given the position it
    was pressed from. Pure naming -- never changes execution."""
    if btc_before < -1e-10 and (
            action == 1 or (action == 2 and sell_closes_both)):
        return "cover"
    return ("hold", "buy", "sell", "short")[int(action)]


def _sum_test_clocks(clocks: list) -> dict | None:
    """Sum per-window test clocks into one exam clock. None unless
    EVERY window carries a well-formed clock -- a partial clock
    presented as the whole exam would be a wrong clock."""
    if not clocks:
        return None
    hours = [[0] * len(TEST_CLOCK_ACTIONS) for _ in range(24)]
    total = 0
    for clock in clocks:
        if not isinstance(clock, dict):
            return None
        rows = clock.get("hours")
        if not isinstance(rows, list) or len(rows) != 24:
            return None
        for h, row in enumerate(rows):
            if not isinstance(row, list) or len(row) != len(TEST_CLOCK_ACTIONS):
                return None
            for j, v in enumerate(row):
                if not isinstance(v, int) or v < 0:
                    return None
                hours[h][j] += v
                total += v
    return {"from": clocks[0].get("from"), "to": clocks[-1].get("to"),
            "total": total, "hours": hours}


def evaluate_ppo(model_path: Path, sup, p_up, episodes: int = 10,
                 feature_columns=None) -> dict:
    """Deterministic rollouts on ONE evaluation window: chronological,
    non-overlapping episodes (240 decision candles / 24h = 10 days) with
    NEXT-CANDLE-OPEN fills (v4) -- the duel grades carry the execution lag
    every real fill has instead of the optimistic same-close fill.

    Returns mean episode reward plus a risk-adjusted backtest score:
    score = total day-P&L - 0.5 * worst within-episode drawdown, where the
    drawdown is measured on each episode's own equity curve (audit
    2026-10-20: the old code drew the "drawdown" from the cumulative sum
    of per-episode P&Ls in seed order -- not chronological, not an equity
    curve -- so intra-episode drawdowns were invisible and the same market
    moves were double-counted across overlapping episodes).
    Promotion uses the score, not raw reward -- a challenger must make money
    without wild swings to take the crown. `bench_pnl` is the buy-and-hold
    result over the same window: the yardstick that can't be flattered.
    """
    import os

    from stable_baselines3 import PPO

    n = len(sup)
    assert n >= episodes * 24, f"holdout too short: {n} candles"
    starts = [k * 24 for k in range(episodes)]

    model = PPO.load(model_path)
    rewards, pnls, trips, ep_dds = [], [], [], []
    action_counts = {"hold": 0, "buy": 0, "sell": 0, "short": 0}
    # Test clock (2026-12-11): every decision this window, bucketed by
    # Detroit hour. Instrumentation only -- counting the button the
    # brain already pressed, from the position it pressed it in.
    clock_hours = [[0] * len(TEST_CLOCK_ACTIONS) for _ in range(24)]
    clock_from = clock_to = None
    # Unique scratch DB per process (audit 2026-10-20): the fixed /tmp
    # path collided when a manual evaluation overlapped the nightly run.
    tmp = Path("/tmp") / f"tam_eval_{os.getpid()}.db"
    if tmp.exists():
        tmp.unlink()
    try:
        for ep, start in enumerate(starts):
            broker = PaperBroker(tmp, starting_balance=100_000,
                                 max_position_pct=0.25, stop_loss_pct=0.05)
            env = TradingEnv(sup, p_up, broker, fill_mode="next_open",
                             feature_columns=feature_columns)
            obs, _ = env.reset(seed=ep, options={"start": start})
            start_eq = env._day_start_equity
            curve = [start_eq]  # within-episode equity curve
            done, ep_r = False, 0.0
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                action_counts[["hold", "buy", "sell", "short"][int(action)]] += 1
                candle_ts = sup.index[env._cursor]
                named = _clock_action(
                    int(action), env.broker.btc,
                    # getattr: production env has no sell_closes_both
                    # (lab-only flag) -- absence means production buttons.
                    getattr(env, "sell_closes_both", False))
                clock_hours[_detroit_hour(candle_ts)][
                    TEST_CLOCK_ACTIONS.index(named)] += 1
                stamp = pd.Timestamp(candle_ts)
                if stamp.tzinfo is None:
                    stamp = stamp.tz_localize("UTC")
                iso = stamp.tz_convert("UTC").isoformat()
                clock_from = iso if clock_from is None else clock_from
                clock_to = iso
                obs, r, done, _, _ = env.step(int(action))
                ep_r += r
                curve.append(env._prev_eq)
            rewards.append(ep_r)
            pnls.append(env._prev_eq - start_eq)
            trips.append(env._round_trips)
            c = np.array(curve)
            ep_dds.append(float(np.max(np.maximum.accumulate(c) - c)))
    finally:
        tmp.unlink(missing_ok=True)
    total = float(np.sum(pnls))
    max_dd = float(np.max(ep_dds)) if ep_dds else 0.0
    total_actions = sum(action_counts.values()) or 1
    closes = sup["close"].to_numpy(dtype=float)
    bench = float(100_000.0 * (closes[-1] / closes[0] - 1.0)) if len(closes) > 1 else 0.0
    return {
        "mean_reward": float(np.mean(rewards)),
        "total_pnl": total,
        "max_drawdown": max_dd,
        "mean_drawdown": float(np.mean(ep_dds)) if ep_dds else 0.0,
        "score": total - 0.5 * max_dd,
        "bench_pnl": bench,
        "episodes": episodes,
        "round_trips_per_day": float(np.mean(trips)) if trips else 0.0,
        "action_mix": {k: round(v / total_actions, 3)
                       for k, v in action_counts.items()},
        "test_clock": {"from": clock_from, "to": clock_to,
                       "total": int(sum(action_counts.values())),
                       "hours": clock_hours},
    }


# -- v4 helpers: champion rollback shelf + lab notebook ----------------

def archive_champions(tag: str) -> None:
    """Copy the current champions onto the rollback shelf before any are
    replaced (v4): if a midnight promotion ever turns out bad, the
    previous brain can be restored in one step instead of retraining our
    way out. Keeps the newest 5 snapshots."""
    import shutil

    shelf = MODELS / "archive"
    shelf.mkdir(parents=True, exist_ok=True)
    dest = shelf / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}_{tag}"
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("ppo_champion.zip", "stacker_champion.pkl",
                 "stacker_champion.json"):
        src = MODELS / name
        if src.exists():
            shutil.copy2(src, dest / name)
    snaps = sorted(p for p in shelf.iterdir() if p.is_dir())
    for old in snaps[:-5]:
        shutil.rmtree(old, ignore_errors=True)


def add_lab_note(title: str, detail: str) -> None:
    """Append an entry to the lab notebook (data/lab_notes.json): the
    human-readable paper trail of what was tried and what happened,
    surfaced in the Training Lab."""
    path = DATA / "lab_notes.json"
    notes = []
    if path.exists():
        try:
            notes = json.loads(path.read_text())
        except Exception:
            notes = []
    notes.append({"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "title": title, "detail": detail})
    # The notebook is the paper trail the dashboards' name/version
    # derivations read by exact timestamp -- it is NEVER truncated.
    # (The old notes[-30:] cap silently evicted the 2026-10-21
    # "Features v5.1 migration" note once the file filled, and run 16
    # lost its v5.1 attestation; display windowing lives in the feed
    # builders, not here.)
    path.write_text(json.dumps(notes))


def evaluate_windows(model_path: Path, windows, p_ups,
                     feature_columns=None) -> dict | None:
    """Grade one brain across all gate windows; None if it cannot run.
    `feature_columns` threads the brain's own feature set into the
    grading env (features-v6 study, 2026-10-25); None is the
    production set, unchanged."""
    per = []
    try:
        for w_sup, w_pup in zip(windows, p_ups):
            per.append(evaluate_ppo(model_path, w_sup, w_pup,
                                    feature_columns=feature_columns))
    except Exception as e:
        print(f"evaluation failed for {model_path} ({type(e).__name__}): {e}",
              flush=True)
        return None
    agg = float(np.mean([w["score"] for w in per]))
    return {"windows": per, "agg_score": agg,
            "total_pnl": float(np.sum([w["total_pnl"] for w in per])),
            "mean_reward": float(np.mean([w["mean_reward"] for w in per]))}


def _agg(res) -> dict:
    """Flatten a 3-window evaluation into the run-record shape.

    Completeness rule (perfection pass, 2026-10-25): EVERYTHING
    evaluate_ppo computes must survive into the registry -- the old
    flattening silently dropped the per-window `episodes` count (so
    the Training Lab rendered "Episodes judged —" for every modern
    duel), the per-window drawdowns, mean_drawdown, and
    round_trips_per_day. `episodes` here is the TOTAL episodes judged
    across the duel (3 windows x episodes-per-window; the per-window
    count rides in each windows[] entry). The one deliberate
    exception is action_mix: only the LAST window's mix is recorded,
    by design -- the dashboard labels it exactly that ("last grading
    window"), and the floor reads the same recorded mix. The test
    clock (2026-12-11) is the opposite: summed over ALL windows, so
    the Lab clock shows every decision of the whole exam."""
    if res is None:
        return {"mean_reward": -999.0, "total_pnl": 0.0,
                "max_drawdown": 0.0, "mean_drawdown": 0.0,
                "bench_pnl": 0.0, "episodes": 0,
                "round_trips_per_day": 0.0, "test_clock": None,
                "score": -1e9, "runnable": False}
    ws = res["windows"]
    return {"score": res["agg_score"], "total_pnl": res["total_pnl"],
            "mean_reward": res["mean_reward"],
            "max_drawdown": float(max(w["max_drawdown"] for w in ws)),
            "mean_drawdown": float(np.mean([w["mean_drawdown"]
                                            for w in ws])),
            "bench_pnl": float(sum(w["bench_pnl"] for w in ws)),
            "episodes": int(sum(w["episodes"] for w in ws)),
            "round_trips_per_day": float(np.mean(
                [w["round_trips_per_day"] for w in ws])),
            "action_mix": ws[-1]["action_mix"],
            "test_clock": _sum_test_clocks(
                [w.get("test_clock") for w in ws]),
            "windows": [{"score": round(w["score"], 2),
                         "pnl": round(w["total_pnl"], 2),
                         "bench": round(w["bench_pnl"], 2),
                         "dd": round(w["max_drawdown"], 2),
                         "mdd": round(w["mean_drawdown"], 2),
                         "mr": round(w["mean_reward"], 3),
                         "episodes": int(w["episodes"])} for w in ws],
            "runnable": True}


# -- lab champion feature sets (seat separation, 2026-10-25) ---------

def _champion_meta() -> dict:
    """The lab stacker champion's metadata sidecar, written at
    install time. Champions crowned from 2026-10-25 on carry a
    `feature_set` tag (and their feature columns); older champions
    predate the tag and are the production 21-feature recipe."""
    p = MODELS / "stacker_champion.json"
    if p.exists():
        try:
            meta = json.loads(p.read_text())
            return meta if isinstance(meta, dict) else {}
        except Exception:
            return {}
    return {}


def champion_holdout_frame(df: pd.DataFrame, hold_sup: pd.DataFrame,
                           meta: dict) -> tuple[pd.DataFrame, str]:
    """The feature frame the LAB stacker champion must be graded
    on, rows aligned to the holdout (`hold_sup`) timestamps.

    The Training Lab and the live driver's seat are separate
    (Kass, 2026-10-25): the lab holds the crowns, and a lab
    champion may be trained on a feature set the production path
    does not use -- Champion #2 (run 64) reads the matrix-v3
    scored frame. Grading it on the production 21 columns would
    grade a different brain than the one holding the crown, so
    the frame follows the champion metadata's feature_set tag:
      prod21    -> the production feature matrix (the default;
                   every champion before the separation).
      scored102 -> src/features/scored_features.py's frame,
                   restricted to the champion's recorded columns.
      pick2_98  -> src/features/pick2_features.py's frame (the
                   scored102 frame plus Pick #2's four causal
                   features, 98 columns), restricted to the
                   champion's recorded columns. Added 2026-10-27
                   when run 73 was crowned Lab Stacker Champion
                   #4 (Muse's ruling under Kass's delegation).
    An unknown tag raises -- a silent fallback would misgrade
    the champion and corrupt every verdict built on the grade."""
    tag = (meta or {}).get("feature_set", "prod21")
    if tag == "prod21":
        X, _ = feature_matrix(hold_sup)
        return X, tag
    if tag == "scored102":
        from features import scored_features
        frame, cols = scored_features.build_scored_frame(df)
        want = list((meta or {}).get("feature_columns") or cols)
        return frame.reindex(hold_sup.index)[want], tag
    if tag == "pick2_98":
        from features import pick2_features
        frame, cols, _ev = pick2_features.build_pick2_frame(df)
        want = list((meta or {}).get("feature_columns") or cols)
        return frame.reindex(hold_sup.index)[want], tag
    if tag == "ha10":
        # Champion #6 (run 110, Muse's Pick #11, crowned 2026-11-05):
        # the 10-value Heikin-Ashi candle matrix (models.muse_pick10),
        # restricted to the champion's recorded columns.
        from models.muse_pick10 import build_ha_matrix
        frame = build_ha_matrix(df)
        want = list((meta or {}).get("feature_columns")
                    or list(frame.columns))
        return frame.reindex(hold_sup.index)[want], tag
    raise ValueError(f"unknown champion feature_set tag: {tag!r}")


# -- the two-part promotion floor (Kass decision 2026-10-22) ----------

def _usd(x: float) -> str:
    return f"{'-' if x < 0 else ''}${abs(x):,.0f}"


def gate_decision(chall: dict, formula_pass: bool) -> tuple[bool, str | None]:
    """Two-part floor on top of the v4 relative gate formula.

    The formula alone is purely relative: against a champion that lost
    $4,485 on the gate windows, a challenger losing $175 formally
    "passes" (lab runs 21/24/26 all formula-passed while losing money,
    and run 20 formula-passed without placing a single trade). Kass's
    rule (decided 2026-10-22, option 1): a challenger is promotable
    only if the formula passes AND it (1) actually traded -- non-hold
    share >= 10% of its recorded action mix, (2) made money -- total
    duel P&L strictly > $0, and (3) beat doing nothing -- total duel
    P&L strictly > buy-and-hold over the same windows.

    `chall` is the flattened run-record dict (total_pnl / bench_pnl /
    action_mix). Returns (promotable, floor_failure): floor_failure is
    None when the floor passes, and also when the formula itself
    failed -- that case keeps the formula's own recorded reason.
    """
    if not formula_pass:
        return False, None
    mix = chall.get("action_mix") or {}
    # Recorded mixes are rounded to 3 decimals in evaluate_ppo; round
    # the complement the same way so hold=0.90 reads as exactly 10%
    # activity instead of the float artifact 1 - 0.9 = 0.09999...
    non_hold = round(1.0 - float(mix.get("hold", 1.0)), 3)
    if non_hold < 0.10:
        return False, f"floor: activity {non_hold:.1%} < 10%"
    pnl = float(chall.get("total_pnl", 0.0))
    if pnl <= 0.0:
        return False, f"floor: P&L {_usd(pnl)} ≤ $0"
    bench = float(chall.get("bench_pnl", 0.0))
    if pnl <= bench:
        return False, f"floor: P&L {_usd(pnl)} ≤ B&H {_usd(bench)}"
    return True, None


# -- the promotion lock (Kass directive 2026-10-25) -------------------

def _deep_mode() -> bool:
    """TAM_DEEP is set for the weekly deep train. Read at module
    scope on purpose: main() carries a legacy local `import os`
    in its PPO section, which makes `os` a main()-local name for
    the whole function -- reading os.environ earlier in main()
    raises UnboundLocalError."""
    return bool(os.environ.get("TAM_DEEP"))


def promotion_locked() -> bool:
    """Promotion lock (2026-10-25; crowning delegated to Muse
    2026-11-12): the install step of every promotion verdict is
    held by default. A verdict that would promote is recorded as
    PENDING MUSE RULING and the champion files are not touched
    until Muse rules and records it. The lock lifts only when
    TAM_PROMOTION_LOCK=0 is set for a run after a crown ruling,
    never a default. Live-seat changes remain Kass's call."""
    return os.environ.get("TAM_PROMOTION_LOCK", "1") != "0"


def main() -> None:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d")
    print(f"=== nightly retrain {run_id} ===", flush=True)

    # yfinance hiccups at midnight shouldn't kill the whole run: retry.
    df = None
    for attempt in range(3):
        try:
            df = fetch_klines("BTC-USD", interval="1h", period="730d")
            break
        except Exception as e:
            print(f"fetch attempt {attempt + 1} failed: {e}", flush=True)
            if attempt == 2:
                raise
            import time
            time.sleep(30 * (attempt + 1))
    sup = make_supervised(df)
    X, y = feature_matrix(sup)

    # Time holdout: the last 33 days (792 hourly candles) are evaluation
    # ONLY, split into three chronological 11-day windows (264 candles:
    # 10 duel days + 1 buffer day for next-open fills). Nothing trains on
    # them tonight (audit 2026-10-20: the PPO challenger used to train on
    # the full fetched series -- including these exact candles -- minutes
    # before being graded on them). The 3-window gate (v4) means a
    # challenger can no longer take the crown off one lucky window.
    split = len(sup) - 792
    train_sup, hold_sup = sup.iloc[:split], sup.iloc[split:]
    assert train_sup.index.max() < hold_sup.index.min(), "train/holdout overlap"
    windows_sup = [hold_sup.iloc[k * 264:(k + 1) * 264] for k in range(3)]

    # HA stacker line (Kass's Pick #11, crowned Lab Stacker
    # Champion #6 on 2026-11-05; Kass delegated the nightly call
    # to Muse, who chose YES): the nightly stacker challenger is
    # the flat Pick recipe on the 10-value Heikin-Ashi candle
    # matrix, and the PPO's cross-fitted training votes come from
    # the same recipe on the same matrix, so the stacker line is
    # retrained on its own frame every night. The HA recursion
    # runs on the full raw history; rows are then aligned to the
    # supervised train/holdout indexes.
    from models.muse_pick import build_pick_pipeline as _pick_factory
    from models.muse_pick10 import HA_COLUMNS as _HA_COLS
    from models.muse_pick10 import build_ha_matrix as _ha_matrix
    _ha_all = _ha_matrix(df)
    Htr = _ha_all.reindex(train_sup.index)[_HA_COLS]
    Hhold = _ha_all.reindex(hold_sup.index)[_HA_COLS]
    assert Htr.index.equals(train_sup.index)
    assert Hhold.index.equals(hold_sup.index)

    # Promotion lock state + deep-run identity, settled before the
    # stacker block (the block's own promotion logic and the PPO
    # section below both read `locked`).
    locked = promotion_locked()
    deep_run = _deep_mode()
    champ_stacker_sha = _file_sha256(MODELS / "stacker_champion.pkl")
    prior_deep_stacker = deep_stacker_skip(deep_run, run_id,
                                           champ_stacker_sha)
    prior_nightly_stacker = nightly_stacker_skip(deep_run, run_id,
                                                 champ_stacker_sha)
    prior_stacker = (prior_deep_stacker
                     if prior_deep_stacker is not None
                     else prior_nightly_stacker)
    if prior_stacker is not None:
        # Resumed attempt of a run whose stacker challenger was
        # already graded and registered by an earlier attempt of
        # the SAME run (deep: the runs 93/94/95 duplication;
        # nightly: run 129's duplicate grading): skip the whole
        # re-grade/re-register. The two things the PPO section
        # below reads from this block -- champ_meta and the
        # champion's own holdout frame -- are rebuilt here so the
        # duel's votes still come from the lab champion on its own
        # feature set, exactly as on the grading path.
        print(f"stacker: {'deep' if deep_run else 'nightly'} run "
              f"{run_id} already graded and registered its stacker "
              f"challenger (holdout acc "
              f"{prior_stacker.get('challenger_acc')}); skipping "
              f"re-grade on this resumed attempt",
              flush=True)
        archive_champions(run_id)
        # The PPO section cross-fits its training votes on Xtr/ytr,
        # which the grading path computes in the else block -- a
        # resumed attempt still needs them.
        Xtr, ytr = feature_matrix(train_sup)
        champ_meta = _champion_meta()
        champ_Xhold = None
        try:
            champ_Xhold, _skip_tag = champion_holdout_frame(
                df, hold_sup, champ_meta)
        except Exception as e:
            print(f"WARNING: lab champion frame rebuild for the "
                  f"PPO duel failed ({type(e).__name__}: {e}); "
                  f"the PPO section will grade on neutral votes",
                  flush=True)
            champ_Xhold = None
    else:
        # -- stacker challenger --
        # Promotion is judged on the SHARED holdout with a strict >, not by
        # comparing walk-forward accuracies computed on different windows at
        # different times (audit 2026-10-20: the old rule compared tonight's
        # challenger WF accuracy against the champion's stored WF accuracy
        # from its own older window, and promoted on ties).
        from sklearn.metrics import accuracy_score, precision_score

        Xtr, ytr = feature_matrix(train_sup)
        Xhold, yhold = feature_matrix(hold_sup)
        score = train_ha_challenger(Htr, ytr,
                                    MODELS / "stacker_challenger.pkl")
        challenger_model = joblib.load(MODELS / "stacker_challenger.pkl")
        chall_pred = challenger_model.predict(Hhold)
        chall_acc = float(accuracy_score(yhold, chall_pred))
        chall_prec = float(precision_score(yhold, chall_pred, zero_division=0))
        champ_pkl = MODELS / "stacker_champion.pkl"
        champ_score_path = MODELS / "stacker_champion.json"
        champ_meta = _champion_meta()
        champ_run_id = champ_meta.get("run_id")
        champ_Xhold = None
        champ_pred = None
        champ_votes = None
        if champ_pkl.exists():
            champ_model = joblib.load(champ_pkl)
            # Dual-frame grading (seat separation, 2026-10-25): the lab
            # champion is scored on ITS OWN feature set -- the frame
            # follows its metadata tag (see champion_holdout_frame);
            # the challenger above is the HA recipe (since 2026-11-05;
            # before that it stayed on the production 21). A frame
            # failure degrades to the no-champion sentinel with a loud
            # print, the same contract as a missing champion file: the
            # anomaly lands in tonight's record instead of misgrading
            # the champion silently.
            try:
                champ_Xhold, _champ_tag = champion_holdout_frame(
                    df, hold_sup, champ_meta)
                champ_pred = champ_model.predict(champ_Xhold)
                champ_acc = float(accuracy_score(yhold, champ_pred))
                try:
                    champ_votes = champ_model.predict_proba(
                        champ_Xhold)[:, 1]
                except Exception as e:
                    print(f"WARNING: champion vote capture failed "
                          f"({type(e).__name__}: {e}); grading "
                          f"unaffected", flush=True)
                    champ_votes = None
            except Exception as e:
                print(f"WARNING: lab champion could not be graded on "
                      f"its feature set ({type(e).__name__}: {e}); "
                      f"treating it as no champion for tonight's duel",
                      flush=True)
                champ_Xhold, champ_acc = None, -1.0
                champ_pred, champ_votes = None, None
        else:
            champ_acc = -1.0
        stacker_promoted = chall_acc > champ_acc
        stacker_reason = (
            f"HA stacker challenger holdout acc {chall_acc:.4f} > champion {champ_acc:.4f}"
            if stacker_promoted else
            f"HA stacker challenger holdout acc {chall_acc:.4f} did not beat champion {champ_acc:.4f}")
        # Rollback shelf (v4): snapshot the current champions BEFORE any
        # replacement tonight, so a bad promotion can be undone in one step.
        archive_champions(run_id)
        # Promotion lock (Kass, 2026-10-25): a winning challenger is held
        # as PENDING MUSE RULING -- the verdict is graded and recorded
        # exactly as before, but the champion files are NOT replaced and
        # the registry's promoted flag stays 0 until Kass agrees.
        # (`locked` is settled before the stacker block, in main.)
        stacker_pending = stacker_promoted and locked
        stacker_install = stacker_promoted and not locked
        if stacker_pending:
            stacker_reason += (
                " — WOULD PROMOTE: held as PENDING MUSE RULING under "
                "the promotion lock; champion kept")
        if stacker_install:
            (MODELS / "stacker_challenger.pkl").replace(champ_pkl)
            champ_score_path.write_text(json.dumps({
                "accuracy": chall_acc,
                "precision": chall_prec,
                "wf_accuracy": score["accuracy"],
                "wf_precision": score["precision"],
                "folds": score["folds"],
                "model_path": str(champ_pkl),
                "feature_set": "ha10",
                "feature_columns": list(_HA_COLS),
            }))
            # The champion IS the challenger now: the PPO section
            # below must read the new champion's votes on ITS OWN
            # frame (the HA holdout matrix), not on the replaced
            # champion's frame built above.
            champ_Xhold = Hhold
            # The installed meta carries no run_id/crowned_at until
            # the crowning ruling records them; clear the stale
            # identity so the vote export below cannot label the
            # new champion's votes with the old champion's name.
            champ_meta = {}
        # Instrumentation (2026-10-31): capture the challenger's holdout
        # up-probability votes so stacker_run_metrics can persist their
        # summary in the run record. predict_proba feeds NOTHING else --
        # chall_acc / chall_prec above come from predict exactly as
        # before, and the verdict/promotion logic never sees the votes.
        # Any failure here leaves chall_votes=None and the grade stands.
        try:
            chall_votes = challenger_model.predict_proba(Hhold)[:, 1]
        except Exception as e:
            print(f"WARNING: challenger vote capture failed "
                  f"({type(e).__name__}: {e}); grading unaffected",
                  flush=True)
            chall_votes = None
        # Evidence block (Claude round 3 feed extension, Kass
        # approved 2026-12-17): paired McNemar counts, confidence-bin
        # ledgers for both sides, the champion's re-score on this
        # exam, and the exam window/up-share -- all computed from
        # arrays the grader already has. Guarded like the vote
        # histogram: any failure leaves evidence=None and the grade,
        # verdict, and promotion logic are untouched. No champion
        # grade (champ_acc sentinel) -> no evidence block at all,
        # never a fabricated pairing.
        evidence = None
        if champ_pred is not None and champ_acc >= 0:
            try:
                evidence = {
                    "paired": paired_counts(chall_pred, champ_pred,
                                            yhold),
                    "bins_chall": (bin_ledger(chall_votes, yhold)
                                   if chall_votes is not None
                                   else None),
                    "bins_champ": (bin_ledger(champ_votes, yhold)
                                   if champ_votes is not None
                                   else None),
                    "champ_rescore": {
                        "run": champ_run_id,
                        "acc": round(champ_acc, 4),
                        "n": int(len(yhold)),
                        "from": hold_sup.index.min().isoformat(),
                        "to": hold_sup.index.max().isoformat(),
                    },
                    "exam": {
                        "from": hold_sup.index.min().isoformat(),
                        "to": hold_sup.index.max().isoformat(),
                        "n": int(len(yhold)),
                        "up_share": round(float(np.mean(yhold)), 4),
                    },
                }
            except Exception as e:
                print(f"WARNING: evidence persistence failed "
                      f"({type(e).__name__}: {e}); the run record "
                      f"carries no evidence block and grading is "
                      f"unaffected", flush=True)
                evidence = None
        stacker_metrics = stacker_run_metrics(
            chall_acc, champ_acc, score["accuracy"], chall_prec,
            score["folds"], stacker_pending, stacker_reason,
            votes=chall_votes, evidence=evidence,
            failed_stage=stacker_failed_stage(stacker_promoted))
        if deep_run:
            # Tag the row with this deep run's identity so a relaunched
            # attempt of the SAME deep run can find it and skip
            # re-grading (see find_registered_deep_stacker above).
            stacker_metrics["deep"] = True
            stacker_metrics["deep_run_id"] = run_id
            stacker_metrics["champion_stacker_sha256"] = champ_stacker_sha
        else:
            # Tag the row with this nightly run's identity so a
            # relaunched attempt of the SAME night (the PPO phase
            # killed by a runtime restart) can find it and skip
            # re-grading (see find_registered_nightly_stacker
            # above; the run 129 duplicate is what happens without
            # it).
            stacker_metrics["nightly"] = True
            stacker_metrics["nightly_run_id"] = run_id
            stacker_metrics["champion_stacker_sha256"] = champ_stacker_sha
        log_run("stacker", stacker_metrics, stacker_install)
        add_lab_note("Stacker duel — PENDING MUSE RULING"
                     if stacker_pending else "Stacker duel", stacker_reason)
        print(f"stacker: challenger holdout acc={chall_acc:.4f} (wf {score['accuracy']:.4f}) "
              f"champion holdout acc={champ_acc:.4f} promoted={stacker_install} "
              f"pending={stacker_pending}", flush=True)

    # Champion vote export (Claude round 3, Kass's safer route
    # 2026-12-18): production recomputes the reigning champion's
    # hourly votes since crowning and writes data/champion_votes.json
    # (state-synced via optional_whitelist; served as the evidence
    # feed). Guarded: an export failure never fails the retrain.
    try:
        _export_model = joblib.load(MODELS / "stacker_champion.pkl")
        _export = export_champion_votes(
            df, sup, champ_meta, _export_model,
            DATA / "champion_votes.json",
            sha=champ_stacker_sha)
        print(f"champion votes export: {_export}", flush=True)
        write_vote_export_status(
            DATA / "champion_votes_status.json",
            ok=_export is not None,
            run=(champ_meta or {}).get("run_id"),
            n=(_export or {}).get("n"),
            dropped=(_export or {}).get("dropped"),
            error=None if _export is not None else
            "export returned None (missing crowned_at/run_id "
            "or empty since-crowning window)")
    except Exception as e:
        print(f"WARNING: champion vote export failed "
              f"({type(e).__name__}: {e}); retrain unaffected",
              flush=True)
        try:
            write_vote_export_status(
                DATA / "champion_votes_status.json", ok=False,
                run=(champ_meta or {}).get("run_id"),
                error=f"{type(e).__name__}: {e}")
        except Exception:
            pass

    # -- PPO challenger (warm-started) --
    # Trains ONLY on train_sup, with cross-fitted (out-of-fold) stacker
    # votes -- never on the windows it is about to be graded on.
    import os

    from models.ppo_train import train as train_ppo
    stacker_model = joblib.load(MODELS / "stacker_champion.pkl")
    # The duel's P(up) votes come from the lab champion stacker,
    # read on its own feature frame (dual-frame, above): for a
    # prod21 champion champ_Xhold IS the production matrix; for a
    # scored102 champion it is the scored frame over the holdout.
    # If that frame failed to build, the stacker duel above has
    # already recorded the anomaly -- grade tonight's PPO duel on
    # neutral 0.5 votes rather than feeding the brain a frame it
    # cannot read (or crashing the whole run).
    if champ_Xhold is not None:
        p_up_hold_all = stacker_model.predict_proba(champ_Xhold)[:, 1]
    elif champ_meta.get("feature_set", "prod21") != "prod21":
        print("WARNING: lab champion's feature frame unavailable; "
              "grading tonight's PPO duel on neutral 0.5 stacker "
              "votes", flush=True)
        p_up_hold_all = np.full(len(hold_sup), 0.5)
    else:
        p_up_hold_all = stacker_model.predict_proba(
            hold_sup[FEATURE_COLUMNS])[:, 1]
    p_up_windows = [p_up_hold_all[k * 264:(k + 1) * 264] for k in range(3)]
    p_up_train = crossfit_p_up(Htr, ytr,
                               pipeline_factory=_pick_factory)
    # Kass order 2026-12-16: EVERY nightly train runs 300k steps
    # (was 60k nightly / 300k weekly-deep). Deep keeps 300k too --
    # the deep/nightly distinction now lives in identity/resume
    # tagging, not train length.
    deep = bool(os.environ.get("TAM_DEEP"))
    timesteps = 300_000 if deep else 300_000
    challenger_path = train_ppo(
        timesteps=timesteps, warm_start=True,
        champion_path=MODELS / "ppo_champion.zip",
        stacker_path=MODELS / "stacker_champion.pkl",
        db_path=DATA / "train_tmp.db",  # throwaway ledger; live paper.db untouched
        ent_coef=0.05,  # keep exploring; sparse +/-1 rewards need it
        sup=train_sup, p_up=p_up_train,
    )

    formula_pass = False
    floor_fail = None
    if (MODELS / "ppo_champion.zip").exists():
        champ_res = evaluate_windows(MODELS / "ppo_champion.zip",
                                     windows_sup, p_up_windows)
        chall_res = evaluate_windows(challenger_path, windows_sup, p_up_windows)
        champ, chall = _agg(champ_res), _agg(chall_res)
        wins = 0
        if champ_res and chall_res:
            wins = sum(1 for cw, hw in zip(champ_res["windows"],
                                           chall_res["windows"])
                       if hw["score"] > cw["score"])
        # The gate (v4): aggregate score strictly better AND a majority of
        # windows won. One hot window can no longer crown a brain.
        formula_pass = chall_res is not None and (
            champ_res is None or (chall["score"] > champ["score"] and wins >= 2))
        # Two-part floor (Kass, 2026-10-22): the relative formula alone
        # crowns "less bad than a losing champion" -- the challenger
        # must also have traded, made money, and beaten buy-and-hold.
        # ppo_verdict is the WOULD-PROMOTE decision; whether it installs
        # is settled by the promotion lock further below.
        ppo_verdict, floor_fail = gate_decision(chall, formula_pass)
        print(f"ppo gate: challenger agg={chall['score']:.2f} "
              f"(pnl={chall['total_pnl']:.2f}) champion agg={champ['score']:.2f} "
              f"(pnl={champ['total_pnl']:.2f}) windows won={wins}/3 "
              f"deep={deep} verdict_promote={ppo_verdict}", flush=True)
        if chall_res is None:
            ppo_reason = "challenger failed evaluation; champion kept"
        elif floor_fail is not None:
            rel = (f"aggregate {chall['score']:.0f} vs champion "
                   f"{champ['score']:.0f}, won {wins}/3 windows"
                   if champ_res is not None else
                   "champion could not run in the current setup")
            ppo_reason = (f"challenger passed the relative gate ({rel}) "
                          f"but was not promoted — {floor_fail}; "
                          f"champion kept")
        elif champ_res is None:
            # e.g. champion trained on an old feature recipe can't even run
            # in the current env; a runnable challenger that also clears
            # the floor takes the crown (manual recovery on 2026-10-20;
            # now the standard path).
            ppo_reason = ("champion could not run in the current setup, "
                          "so the challenger takes the crown by default "
                          "(gate pass incl. two-part floor)")
        elif ppo_verdict:
            ppo_reason = (f"challenger won {wins}/3 windows, aggregate score "
                          f"{chall['score']:.0f} vs champion {champ['score']:.0f} "
                          f"(next-candle fills; buy-and-hold over the same "
                          f"windows: ${chall['bench_pnl']:+,.0f}) "
                          f"(gate pass incl. two-part floor)")
        else:
            ppo_reason = (f"champion kept: challenger won {wins}/3 windows, "
                          f"aggregate {chall['score']:.0f} vs champion "
                          f"{champ['score']:.0f}")
    else:
        chall = _agg(evaluate_windows(challenger_path, windows_sup, p_up_windows))
        champ = {"mean_reward": -1.0, "total_pnl": 0.0,
                 "max_drawdown": 0.0, "bench_pnl": 0.0, "episodes": 0,
                 "score": -1.0}
        ppo_verdict = True
        ppo_reason = "no champion existed; first challenger would promote"
        print("ppo: no champion yet; first challenger verdict = promote",
              flush=True)
    # Promotion lock (Kass, 2026-10-25): the verdict installs ONLY with
    # the lock lifted. Locked, a passing challenger is recorded as
    # PENDING MUSE RULING and the champion file is not touched --
    # this also closes the no-champion bootstrap path, which is a
    # promotion like any other under Kass's rule.
    ppo_pending = ppo_verdict and locked
    ppo_promoted = ppo_verdict and not locked
    if ppo_pending:
        ppo_reason += (" — WOULD PROMOTE: held as PENDING MUSE RULING "
                       "under the promotion lock; champion kept")
        print("ppo: WOULD PROMOTE — held pending Muse ruling "
              "(promotion lock)", flush=True)
    if ppo_promoted:
        challenger_path.replace(MODELS / "ppo_champion.zip")
    reward_curve = None
    telemetry = None
    curve_path = MODELS / "ppo_challenger_curve.json"
    if curve_path.exists():
        try:
            sidecar = json.loads(curve_path.read_text())
            reward_curve = sidecar.get("curve")
            # SB3 training telemetry (2026-10-26, logging-only
            # capture in ppo_train): entropy / KL / clip / explained
            # variance / value loss, lifted verbatim into the run
            # record for the Training Lab telemetry panel. Runs
            # graded before the capture shipped carry None -- the
            # panel says "not recorded", never a reconstruction.
            telemetry = sidecar.get("telemetry")
        except Exception:
            reward_curve = None
            telemetry = None
    log_run("ppo", {"challenger": chall, "champion": champ,
                    "reason": ppo_reason, "deep": deep,
                    "timesteps": timesteps,
                    "pending_approval": ppo_pending,
                    "failed_stage": ppo_failed_stage(formula_pass,
                                                     floor_fail),
                    "reward_curve": reward_curve,
                    "telemetry": telemetry}, ppo_promoted)
    add_lab_note("PPO promotion gate — PENDING MUSE RULING"
                 if ppo_pending else "PPO promotion gate", ppo_reason)
    print("=== done ===", flush=True)


if __name__ == "__main__":
    main()

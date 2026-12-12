"""PPO trading environment (gymnasium).

From the Notion blueprint:
- State: market data + technical indicators + portfolio status (+ stacker vote).
- Actions: 0 = hold, 1 = buy, 2 = sell, 3 = short (v5: the broker's
  position-aware semantics -- buy covers a short, short closes a long
  through flat, sell reduces a long; one action never flips directly).
- Reward: exactly as specified — per episode (one trading day),
  +1 if the day's net paper P&L > 0, else -1. Sparse, honest, paper-only.

The env wraps PaperBroker so fills, fees, stop-loss and the ledger are real.
One step = one 1h candle. Episode = 24 steps (one day).

Scoring (reward) design, per Kass 2026-10-19 ("however you think the scoring
should go so we get results"):
- Dense per-step signal: mark-to-market percent return of the paper account
  each 1h step, in percentage points, clipped to [-1, 1]. Tells the agent
  immediately whether its position is paying -- price moves, fees and the
  stop-loss all flow through equity, so overtrading is punished by fees and
  bag-holding losers is punished by the market.
- Sparse terminal signal (the original spec, kept): +1 if the day's net
  paper P&L > 0, else -1. The official daily verdict.
Total episode return ~= sum of step returns + the daily verdict.

LAB-ONLY buy-collapse fix (Phase 2, 2026-11-23 -- all default-off, so
the production env is byte-identical to before; the nightly train and
the duel grader never pass these flags):
- symmetric_exit: BUY while short covers the WHOLE short in one
  decision (broker.cover pct=1.0), as one SELL already exits a full
  long. The production tranche cap (25% of equity per BUY) meant a
  full-short exit cost up to 3 decisions vs 1 for a long exit.
- boundary_penalty: at episode end, subtract this much if a position
  is still open -- carrying across the day boundary used to cost
  nothing beyond mark-to-market (the verdict scores unrealized P&L
  and the position then vanishes at reset), so holding-to-the-stop
  was free and covering by decision paid a fee for nothing.
- realized_bonus: on a DECISION-close (position -> flat with no stop
  fill), add realized_bonus * clip(realized round-trip P&L in % of
  day-start equity, -1, 1). The trip's P&L is eq_after(close) -
  eq_after(open): nothing else moves equity mid-trip, so this is the
  trip's market P&L net of the exit fee. It attributes the trip's
  outcome to the closing action -- the dense signal credits the
  market moves while holding but the cover step itself only ever
  showed the fee. Stop-closes get no term: the wedge between closing
  by decision and letting the stop close it is the point.
Action masking is deliberately NOT part of this bundle: Phase 1's
masked rollout proved it cannot create buys (bull-window buy rate
0.4% -> 0.4%), and SELL while flat is already behaviorally identical
to HOLD in this env, so an env-level remap would be a no-op (see
tests/test_ppo_buy_fix.py::test_sell_while_flat_is_hold).

LAB-ONLY Kass design (2026-12-11, sell_closes_both, default OFF):
BUY opens/adds a long only, SHORT opens/adds a short only, SELL
fully closes WHICHEVER position is open (long exit or short cover),
HOLD is the stay-or-go gate. BUY while short and SHORT while long
are no-ops (closing is SELL's job); SELL while flat is a no-op.
Production semantics make SELL a dead button while short and force
covering through BUY -- the BUY-while-short wall (~0% across runs
154/155/162/163). Stops/trailing/fees/tranches unchanged.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

import gymnasium as gym
from gymnasium import spaces

from features.technical_indicators import FEATURE_COLUMNS
from trading.broker import PaperBroker

STATE_FEATURES = FEATURE_COLUMNS + ["stacker_p_up"]


class TradingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        df: pd.DataFrame,
        stacker_p_up: np.ndarray | pd.Series,
        broker: PaperBroker,
        episode_days: int = 1,
        steps_per_day: int = 24,
        min_round_trips: int = 2,
        fill_mode: str = "close",
        feature_columns: list[str] | None = None,
        # LAB-ONLY Phase 2 buy-collapse fix (see module docstring).
        # All default-off: a default-constructed env is the production
        # env, byte-identical in behavior.
        symmetric_exit: bool = False,
        boundary_penalty: float = 0.0,
        realized_bonus: float = 0.0,
        # LAB-ONLY scale diagnostic (2026-12-11, run-153 buy collapse):
        # defaults are the production values, byte-identical behavior.
        # reward_clip: ceiling on the dense per-step reward (prod 1.0).
        # obs_scale_p_up / obs_scale_unrealized: multipliers on the two
        # observation dims whose typical magnitude is far below the
        # rest (centered stacker vote; unrealized P&L as a raw
        # fraction), applied before the final [-1, 1] clip.
        reward_clip: float = 1.0,
        obs_scale_p_up: float = 1.0,
        obs_scale_unrealized: float = 1.0,
        # LAB-ONLY Kass design (2026-12-11, see module docstring).
        sell_closes_both: bool = False,
    ) -> None:
        super().__init__()
        # Feature set (2026-10-25 generalization for the features-v6
        # lab study): defaults to the production FEATURE_COLUMNS, in
        # which case every observation is byte-identical to before.
        # A study passes its own column list and the env serves that
        # state width end to end (state, decision context, obs space).
        self.feature_columns = (list(feature_columns)
                                if feature_columns else list(FEATURE_COLUMNS))
        self.state_features = self.feature_columns + ["stacker_p_up"]
        self.df = df.reset_index(drop=True)
        self.stacker_p_up = np.asarray(stacker_p_up, dtype=float)
        assert len(self.stacker_p_up) == len(self.df), "stacker votes must align with df"
        self.broker = broker
        self.episode_len = episode_days * steps_per_day
        # Kass 2026-10-19: the agent must actually trade to learn -- at least
        # `min_round_trips` completed buy->sell round trips per episode,
        # else a shortfall penalty at episode end (-0.2 per missing trip).
        # Scaled 2026-10-20 for the 1h migration: 5 trips per 96 15m candles
        # -> 2 trips per 24 1h candles keeps roughly the same trading
        # density (one trip per ~12-19 candles) without forcing churn on
        # a timeframe where each candle carries 4x the information.
        self.min_round_trips = min_round_trips
        self._round_trips = 0
        # LAB-ONLY Phase 2 flags (default-off == production behavior).
        self.symmetric_exit = bool(symmetric_exit)
        self.boundary_penalty = float(boundary_penalty)
        self.realized_bonus = float(realized_bonus)
        self.reward_clip = float(reward_clip)
        self.obs_scale_p_up = float(obs_scale_p_up)
        self.obs_scale_unrealized = float(obs_scale_unrealized)
        self.sell_closes_both = bool(sell_closes_both)
        # Post-trade equity at which the current position opened (the
        # realized-P&L term's baseline); None while flat.
        self._open_eq: float | None = None
        # Fill timing (v4): "close" = orders fill at the decision candle's
        # close (training default; matches live, where the decision happens
        # the moment the candle closes). "next_open" = orders fill at the
        # NEXT candle's open -- used by duel evaluation so grades carry the
        # execution lag every real fill has, instead of the optimistic
        # same-close fill.
        assert fill_mode in ("close", "next_open")
        self.fill_mode = fill_mode

        # Features v3 contract (2026-10-20): every observation component
        # lives in [-1, 1] -- features by construction, the rest by the
        # transforms in _state plus a final clip guard.
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(len(self.state_features) + 3,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(4)  # hold / buy / sell / short
        self._cursor = 0
        self._episode_start = 0
        self._day_start_equity = 0.0

    # -- helpers ------------------------------------------------------
    def _state(self, i: int) -> np.ndarray:
        row = self.df.iloc[i]
        price = float(row["close"])
        # stacker p_up is a probability in [0, 1]; center it to [-1, 1].
        p_up_c = self.obs_scale_p_up * (2.0 * float(self.stacker_p_up[i]) - 1.0)
        market = [float(row[c]) for c in self.feature_columns] + [p_up_c]
        eq = self.broker.equity(price)
        # cash/btc fractions already live in [0, 1]; unrealized_pct is an
        # unbounded return, so clip it. Final clip is a belt-and-braces
        # guard for the whole vector (features v3 contract).
        port = [
            self.broker.cash / max(eq, 1e-9),
            self.broker.btc * price / max(eq, 1e-9),
            self.obs_scale_unrealized * self.broker.unrealized_pct(price),
        ]
        state = np.array(market + port, dtype=np.float32)
        return np.clip(state, -1.0, 1.0).astype(np.float32)

    # -- gym API ------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        # Every episode starts from the same clean account (audit
        # 2026-10-20: episodes used to share one broker, so positions and
        # equity carried across "days" and a carried position was revalued
        # at a random other date's price on each reset).
        self.broker.reset_state()
        max_start = len(self.df) - self.episode_len
        if options and "start" in options:
            # Pinned start (evaluation): chronological, non-overlapping
            # episodes instead of random overlapping windows.
            self._episode_start = min(int(options["start"]), max_start)
        else:
            self._episode_start = int(self.np_random.integers(0, max_start))
        self._cursor = self._episode_start
        price = float(self.df.iloc[self._cursor]["close"])
        # Equity at the previous step's price: the dense reward measures the
        # market move over each interval on the position we actually held.
        self._prev_eq = self.broker.equity(price)
        self._day_start_equity = self._prev_eq
        self._round_trips = 0
        self._open_eq = None
        return self._state(self._cursor), {}

    def _decision_context(self, i: int) -> str:
        """JSON snapshot stored on fills made from this decision row."""
        row = self.df.iloc[i]
        feats = [round(float(row[c]), 4) for c in self.feature_columns]
        return json.dumps({"f": feats, "p": round(float(self.stacker_p_up[i]), 4)})

    def _atr_pct(self, i: int) -> float | None:
        row = self.df.iloc[i]
        if "atr_pct_raw" not in row:
            return None
        val = float(row["atr_pct_raw"])
        return val if np.isfinite(val) and val > 0 else None

    def _execute(self, action: int, price: float, ts: str, ctx: str,
                 atr: float | None) -> None:
        """Dispatch one decision to the broker at `price`.

        Production semantics (default) are exactly the historical
        branches. With sell_closes_both (Kass 2026-12-11, lab-only):
        BUY only opens/adds a long, SHORT only opens/adds a short,
        SELL fully closes whichever position is open."""
        if self.sell_closes_both:
            if action == 1 and self.broker.btc >= 0:
                self.broker.buy(price, reason="ppo", ts=ts,
                                atr_pct=atr, context=ctx)
            elif action == 2:
                if self.broker.btc > 0:
                    self.broker.sell(price, reason="ppo", ts=ts,
                                     context=ctx)
                elif self.broker.btc < 0:
                    self.broker.cover(price, reason="cover", ts=ts,
                                      context=ctx)
            elif action == 3 and self.broker.btc <= 0:
                self.broker.short_open(price, reason="ppo", ts=ts,
                                       atr_pct=atr, context=ctx)
            return
        if action == 1:
            if self.symmetric_exit and self.broker.btc < 0:
                # LAB-ONLY: one decision exits a full short, as one
                # SELL exits a full long (production: tranche-capped
                # cover via broker.buy, up to 3 BUYs for a full exit).
                self.broker.cover(price, reason="cover", ts=ts,
                                  context=ctx)
            else:
                self.broker.buy(price, reason="ppo", ts=ts,
                                atr_pct=atr, context=ctx)
        elif action == 2:
            self.broker.sell(price, reason="ppo", ts=ts, context=ctx)
        elif action == 3:
            self.broker.short_open(price, reason="ppo", ts=ts,
                                   atr_pct=atr, context=ctx)

    def step(self, action: int):
        i = self._cursor
        row = self.df.iloc[i]
        ctx = self._decision_context(i)
        atr = self._atr_pct(i)
        btc_pre = self.broker.btc
        held_before = abs(btc_pre) > 1e-10

        if self.fill_mode == "next_open" and i + 1 < len(self.df):
            # Duel/evaluation timing: the decision made on candle i fills at
            # candle i+1's OPEN, then the broker's exit rules watch candle
            # i+1. Equity is marked at candle i+1's close.
            erow = self.df.iloc[i + 1]
            open_px = float(erow["open"])
            close_px = float(erow["close"])
            low_px = float(erow["low"]) if "low" in erow else close_px
            high_px = float(erow["high"]) if "high" in erow else close_px
            ets = str(erow.name)
            self._execute(action, open_px, ets, ctx, atr)
            stop_fill = self.broker.check_stop(
                close_px, ts=ets, low=low_px, high=high_px, context=ctx)
            mark_price = close_px
        else:
            price = float(row["close"])
            low = float(row["low"]) if "low" in row else price
            high = float(row["high"]) if "high" in row else price
            ts = str(row.name)
            # Exit rules enforced by the broker on every candle
            # (wick-throughs count), like live.
            stop_fill = self.broker.check_stop(price, ts=ts, low=low,
                                               high=high, context=ctx)
            self._execute(action, price, ts, ctx, atr)
            mark_price = price

        # A stop-out is the broker's exit, not the agent completing a
        # trade: it does not satisfy the activity quota (audit 2026-10-20).
        # v5: a completed round trip in EITHER direction counts (long
        # buy->sell, short open->cover, or a through-flat action close).
        decision_close = (held_before and abs(self.broker.btc) <= 1e-10
                          and stop_fill is None)
        if decision_close:
            self._round_trips += 1

        # Dense signal: per-step log return on equity, in percentage points,
        # clipped to [-1, 1] -- computed AFTER the action executes (audit
        # 2026-10-20: the old code measured equity pre-trade and then reset
        # the baseline to the post-trade equity at the same price, so the
        # 0.15% fee landed between baselines and cancelled out of the
        # learning signal entirely; churn looked free). Post-trade equity
        # at the mark price captures both the market move on the held
        # position and the fee the trade just paid. Log form keeps the
        # signal stationary across compounding (a +1% then -1% move nets
        # to ~zero, unlike raw percent changes).
        eq_after = self.broker.equity(mark_price)
        prev = max(self._prev_eq, 1e-9)
        step_r = 100.0 * float(np.log(eq_after / prev))
        reward = float(np.clip(step_r, -self.reward_clip, self.reward_clip))
        self._prev_eq = eq_after

        # LAB-ONLY realized-P&L term (see module docstring): a
        # decision-close credits the closing step with the round
        # trip's realized P&L (eq_after at close minus eq_after at
        # open, as % of day-start equity, clipped to +/-1). A
        # stop-close gets nothing -- the wedge is the point.
        if decision_close and self.realized_bonus and self._open_eq is not None:
            realized_pct = (100.0 * (eq_after - self._open_eq)
                            / max(self._day_start_equity, 1e-9))
            reward += self.realized_bonus * float(
                np.clip(realized_pct, -1.0, 1.0))
        # Track the equity at which the CURRENT position opened: it
        # resets whenever a fresh position opens (flat before this
        # step, or the stop closed the old one and this step's action
        # opened a new one) and clears whenever the account is flat.
        btc_post = self.broker.btc
        if abs(btc_post) <= 1e-10:
            self._open_eq = None
        elif abs(btc_pre) <= 1e-10 or stop_fill is not None:
            self._open_eq = eq_after

        self._cursor += 1
        done = (self._cursor - self._episode_start) >= self.episode_len
        done = bool(done) or self._cursor >= len(self.df) - 1

        if done:
            # The daily verdict (original spec): +1 profitable day, else -1.
            day_pnl = self._prev_eq - self._day_start_equity
            reward += 1.0 if day_pnl > 0 else -1.0
            # Activity rule: trading is mandatory while learning. A flat day
            # (no round trips) can no longer tie a well-traded day.
            reward -= 0.2 * max(0, self.min_round_trips - self._round_trips)
            # LAB-ONLY boundary penalty (see module docstring): ending
            # the episode with an open position costs this much --
            # carrying across the boundary is no longer free.
            if self.boundary_penalty and abs(self.broker.btc) > 1e-10:
                reward -= self.boundary_penalty
        obs = self._state(min(self._cursor, len(self.df) - 1))
        return obs, reward, done, False, {}

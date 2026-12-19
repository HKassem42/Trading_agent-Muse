"""Book #6 backtester: 6h decision clock, hourly stop management.

Execution semantics (pinned by hand-computed tests):
- A decision at T (00/06/12/18 UTC) fills at the OPEN of the bar
  starting at T — the next bar after the last closed bar the decision
  was formed on. No other fill price is ever used for entries/adds.
- Stops are checked hourly against the bar range. PESSIMISTIC same-bar
  ordering: if a bar touches both the stop and a profit level (+1R BE
  ratchet, +2R trail, pyramid trigger), the stop fills and nothing
  else happens that bar. Ratchets earned in a bar take effect from the
  NEXT bar (intrabar order is unknowable; we assume the worst).
- A stop gapped through fills at the bar open (worse), never at the
  stop price. Otherwise it fills at the stop price.
- 1R = max(sigma24 HAR at decision, r_floor) as a fraction of entry
  price. Initial qty risks risk_per_r of equity over 1R:
  qty = risk_dollars / (r_frac * entry_price). At R=2% that is a 25%
  notional tranche; at R=4%, 12.5%.
- At +1R (favorable extreme touches entry*(1+side*r_frac)) the stop
  ratchets to entry*(1+side*be_offset) — break-even + 0.30%.
- Past +2R the stop trails the favorable extreme by trail_atr_mult *
  ATR14(1h at entry), ratcheting only in the favorable direction.
- Pyramiding: at 6h decision boundaries only, marked on the last
  closed bar. Tranche 2 adds when mark >= +1R, tranche 3 at >= +2R
  (one add per boundary), each the initial notional, filled at the
  boundary bar's open, total exposure capped at max_exposure of marked
  equity. Never adds to a loser (mark must be at the level).
- Stale: at an hourly close, if held >= stale_hours and mark < +stale_r
  R, exit at the next available bar's open.
- Cooldown: after a stop-out (stop exit with gross loss), same-side
  entries are blocked until exit_fill_time + cooldown_hours.
- Circuit breaker: breaker_n stop-outs within breaker_window_h blocks
  all entries for breaker_pause_h from the last stop-out.
- Turnover: entries per calendar month are counted; entries beyond
  rt_hard_cap_month are blocked (rt_target_month is reported, not
  enforced). Blocked signals are counted by reason, never dropped
  silently.
- Signals while in a position are ignored (no flips; exits are the
  policy's job). Gap bars take no fills and skip the stop check.
- Fees: config.fee * notional on EVERY fill (entry, adds, exit).
- Accounting: cash ledger. Equity mark = cash + qty_signed * close
  (gross of the eventual exit fee). Trade gross = -sum(qty_signed *
  price) over its fills; net = gross - fees; r_multiple = net /
  initial risk dollars.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from book6.config import Book6Config


@dataclass
class BacktestResult:
    trades: pd.DataFrame
    fills: pd.DataFrame
    equity: pd.Series
    stats: dict
    blocked: dict
    open_position: dict | None = None


_TRADE_COLS = ["decision_time", "entry_time", "exit_time", "side",
               "entry_price", "exit_price", "qty", "tranches", "r_frac",
               "risk_dollars", "gross_pnl", "fees", "net_pnl",
               "r_multiple", "exit_reason", "hold_hours"]
_FILL_COLS = ["time", "qty_signed", "price", "fee", "kind"]


def aux_from_features(feats: pd.DataFrame) -> pd.DataFrame:
    """Execution inputs (sigma24 HAR + ATR) from a build_features frame."""
    return pd.DataFrame({"sigma24_har": feats["aux_sigma24_har"],
                         "atr": feats["aux_atr"]}, index=feats.index)


def _aux_from_bars(bars: pd.DataFrame, cfg: Book6Config) -> pd.DataFrame:
    from book6.features import build_features
    feats = build_features(bars, config=cfg)
    return pd.DataFrame({"sigma24_har": feats["aux_sigma24_har"],
                         "atr": feats["aux_atr"]}, index=feats.index)


def run_backtest(bars: pd.DataFrame, decisions: pd.DataFrame,
                 config: Book6Config | None = None,
                 aux: pd.DataFrame | None = None) -> BacktestResult:
    cfg = config or Book6Config()
    if aux is None:
        aux = _aux_from_bars(bars, cfg)
    sig: dict[pd.Timestamp, list[int]] = {}
    for t, row in decisions.iterrows():
        if int(row["side"]) != 0:
            sig.setdefault(pd.Timestamp(t), []).append(int(row["side"]))
    aux = aux[~aux.index.duplicated(keep="first")]

    cash = cfg.initial_equity
    pos = None                 # open position dict
    pending_stop = None        # (price, kind) effective next bar
    pending_exit = None        # reason, fills at next available open
    cooldown_until = {1: None, -1: None}
    stopout_times: list[pd.Timestamp] = []
    breaker_until = None
    rt_counts: dict[str, int] = {}
    fills, trades = [], []
    blocked: dict[str, int] = {}
    equity_idx, equity_val = [], []
    max_exposure = 0.0
    last_close = np.nan

    def block(reason):
        blocked[reason] = blocked.get(reason, 0) + 1

    def marked_equity(price):
        if pos is None or np.isnan(price):
            return cash
        return cash + pos["qty_signed"] * price

    def do_fill(t, qty_signed, price, kind):
        nonlocal cash
        fee = cfg.fee * abs(qty_signed) * price
        cash += -qty_signed * price - fee
        fills.append({"time": t, "qty_signed": qty_signed, "price": price,
                      "fee": fee, "kind": kind})
        pos["fills"].append(fills[-1])
        return fee

    def close_position(t, price, reason):
        nonlocal pos, pending_stop, pending_exit, breaker_until
        do_fill(t, -pos["qty_signed"], price, "exit")
        gross = -sum(f["qty_signed"] * f["price"] for f in pos["fills"])
        fees = sum(f["fee"] for f in pos["fills"])
        net = gross - fees
        trades.append({
            "decision_time": pos["decision_time"], "entry_time": pos["entry_time"],
            "exit_time": t, "side": pos["side"],
            "entry_price": pos["entry_price"], "exit_price": price,
            "qty": abs(pos["qty_signed"]), "tranches": pos["tranches"],
            "r_frac": pos["r_frac"], "risk_dollars": pos["risk_dollars"],
            "gross_pnl": gross, "fees": fees, "net_pnl": net,
            "r_multiple": net / pos["risk_dollars"],
            "exit_reason": reason,
            "hold_hours": (t - pos["entry_time"]).total_seconds() / 3600,
        })
        if reason.startswith("stop") and gross < 0:
            cooldown_until[pos["side"]] = \
                t + pd.Timedelta(hours=cfg.cooldown_hours)
            stopout_times.append(t)
            recent = [s for s in stopout_times
                      if t - s <= pd.Timedelta(hours=cfg.breaker_window_h)]
            if len(recent) >= cfg.breaker_n:
                breaker_until = t + pd.Timedelta(hours=cfg.breaker_pause_h)
        pos, pending_stop, pending_exit = None, None, None

    bar_times = bars.index
    # numpy bar arrays: identical values/logic to per-row iloc access,
    # far faster on long slices (challenger null backtests)
    _open = bars["open"].to_numpy(float)
    _high = bars["high"].to_numpy(float)
    _low = bars["low"].to_numpy(float)
    _close = bars["close"].to_numpy(float)
    _gap = bars["is_gap"].to_numpy(bool) if "is_gap" in bars.columns \
        else np.zeros(len(bars), bool)
    for i, t in enumerate(bar_times):
        op, hi, lo, cl = _open[i], _high[i], _low[i], _close[i]
        is_gap = bool(_gap[i]) or np.isnan(op)
        # ratchets earned last bar take effect now
        if pos is not None and pending_stop is not None:
            price, kind = pending_stop
            better = price > pos["stop"] if pos["side"] == 1 \
                else price < pos["stop"]
            if better:
                pos["stop"], pos["stop_kind"] = price, kind
            pending_stop = None

        is_decision = t.hour in (0, 6, 12, 18) and t.minute == 0
        # ---- pending stale exit fills at this open
        if pos is not None and pending_exit and not is_gap:
            close_position(t, float(op), pending_exit)
        # ---- pyramid add at decision boundary (mark = last closed bar)
        if pos is not None and is_decision and not is_gap \
                and not np.isnan(last_close):
            s = pos["side"]
            mark_r = s * (last_close / pos["entry_price"] - 1) / pos["r_frac"]
            want = None
            if pos["tranches"] == 1 and mark_r >= cfg.pyramid_levels_r[0]:
                want = cfg.pyramid_levels_r[0]
            elif pos["tranches"] == 2 and len(cfg.pyramid_levels_r) > 1 \
                    and mark_r >= cfg.pyramid_levels_r[1]:
                want = cfg.pyramid_levels_r[1]
            if want is not None:
                eq = marked_equity(last_close)
                # room net of the add's own fee, so marked exposure
                # after the fill is <= cap at the fill price
                room = (cfg.max_exposure * eq - abs(pos["qty_signed"])
                        * float(op)) / (1 + cfg.max_exposure * cfg.fee)
                add_notional = min(pos["tranche_notional"], room)
                if add_notional > 0:
                    qty = s * add_notional / float(op)
                    do_fill(t, qty, float(op), "pyramid")
                    pos["qty_signed"] += qty
                    pos["tranches"] += 1
        # ---- entry signal(s), evaluated in row order
        for s in sig.get(t, []):
                if s == -1 and not cfg.allow_shorts:
                    block("shorts_off")
                elif pos is not None:
                    block("in_position")
                elif cooldown_until[s] is not None and t < cooldown_until[s]:
                    block("cooldown")
                elif breaker_until is not None and t < breaker_until:
                    block("circuit_breaker")
                elif rt_counts.get(t.strftime("%Y-%m"), 0) >= cfg.rt_hard_cap_month:
                    block("rt_cap")
                elif is_gap:
                    block("gap")
                else:
                    a = aux.loc[t] if t in aux.index else None
                    sigma = float(a["sigma24_har"]) if a is not None else np.nan
                    atr = float(a["atr"]) if a is not None else np.nan
                    if np.isnan(sigma):
                        block("no_sigma")
                    elif np.isnan(atr):
                        block("no_atr")
                    else:
                        r_frac = max(sigma, cfg.r_floor)
                        eq = cash  # flat: cash is equity
                        risk_dollars = cfg.risk_per_r * eq
                        entry = float(op)
                        size_frac = cfg.short_size_frac if s == -1 else 1.0
                        qty = s * size_frac * risk_dollars / (r_frac * entry)
                        pos = {
                            "side": s, "decision_time": t, "entry_time": t,
                            "entry_price": entry, "qty_signed": qty,
                            "tranches": 1, "r_frac": r_frac,
                            "risk_dollars": risk_dollars,
                            "tranche_notional": size_frac * risk_dollars
                            / r_frac,
                            "trail_atr_mult": (
                                cfg.short_trail_atr_mult
                                if s == -1
                                and cfg.short_trail_atr_mult is not None
                                else cfg.trail_atr_mult),
                            "stale_hours": (
                                cfg.short_stale_hours
                                if s == -1
                                and cfg.short_stale_hours is not None
                                else cfg.stale_hours),
                            "stop": entry * (1 - s * r_frac), "stop_kind": "stop",
                            "extreme": entry, "atr": atr, "fills": [],
                            "be_done": False, "trail_active": False,
                            "partial_done": False,
                        }
                        do_fill(t, qty, entry, "entry")
                        rt_counts[t.strftime("%Y-%m")] = \
                            rt_counts.get(t.strftime("%Y-%m"), 0) + 1
        # ---- hourly stop check (pessimistic: stop before profit levels)
        if pos is not None and not is_gap:
            s = pos["side"]
            hi, lo, op = float(hi), float(lo), float(op)
            stop_hit = lo <= pos["stop"] if s == 1 else hi >= pos["stop"]
            if stop_hit:
                fill = op if (s == 1 and op < pos["stop"]) or \
                    (s == -1 and op > pos["stop"]) else pos["stop"]
                kind = {"stop": "stop", "be": "stop_be",
                        "trail": "stop_trail"}[pos["stop_kind"]]
                close_position(t, float(fill), kind)
            else:
                pos["extreme"] = max(pos["extreme"], hi) if s == 1 \
                    else min(pos["extreme"], lo)
                fav = s * ((hi if s == 1 else lo) / pos["entry_price"] - 1) \
                    / pos["r_frac"]
                cand = []
                if fav >= 1.0 and not pos["be_done"]:
                    pos["be_done"] = True
                    cand.append((pos["entry_price"] * (1 + s * cfg.be_offset),
                                 "be"))
                if fav >= 2.0:
                    pos["trail_active"] = True
                # partial take (challenger1): once, first bar reaching
                # +partial_take_r R with stop untouched (stop branch
                # above already won any same-bar conflict). Fill at
                # the level, or at the open if the bar gapped beyond
                # it. Fee on the fill like every fill. Remainder keeps
                # BE/trail/pyramid/stale exactly as seated.
                if (cfg.partial_take_r is not None
                        and not pos["partial_done"]
                        and fav >= cfg.partial_take_r):
                    level = pos["entry_price"] * (
                        1 + s * cfg.partial_take_r * pos["r_frac"])
                    fill = op if s * (op - level) > 0 else level
                    do_fill(t, -cfg.partial_frac * pos["qty_signed"],
                            float(fill), "partial")
                    pos["qty_signed"] *= (1.0 - cfg.partial_frac)
                    pos["partial_done"] = True
                if pos["trail_active"]:
                    cand.append((pos["extreme"]
                                 - s * pos["trail_atr_mult"] * pos["atr"],
                                 "trail"))
                if cand:
                    # most favorable candidate wins, effective next bar
                    pending_stop = max(cand, key=lambda x: s * x[0])
                # stale check at bar close
                held_h = (t + pd.Timedelta(hours=1)
                          - pos["entry_time"]).total_seconds() / 3600
                mark_r = s * (float(cl) / pos["entry_price"] - 1) \
                    / pos["r_frac"]
                if held_h >= pos["stale_hours"] and mark_r < cfg.stale_r:
                    pending_exit = "stale"
        # ---- mark
        if not is_gap:
            last_close = float(cl)
        eq = marked_equity(last_close)
        equity_idx.append(t)
        equity_val.append(eq)
        if pos is not None and not np.isnan(last_close) and eq > 0:
            max_exposure = max(max_exposure,
                               abs(pos["qty_signed"]) * last_close / eq)

    # signals with no bar at all in the frame
    for t in sig:
        if t not in bar_times:
            block("no_bar")

    open_position = None
    if pos is not None:
        if cfg.force_close_end and not np.isnan(last_close):
            close_position(bar_times[-1], last_close, "end")
            equity_val[-1] = cash
        else:
            open_position = {k: pos[k] for k in
                             ("side", "entry_time", "entry_price",
                              "qty_signed", "tranches", "r_frac", "stop")}

    trades_df = pd.DataFrame(trades, columns=_TRADE_COLS)
    fills_df = pd.DataFrame(fills, columns=_FILL_COLS)
    equity = pd.Series(equity_val, index=pd.DatetimeIndex(equity_idx),
                       name="equity")
    stats = _stats(trades_df, equity, cfg, rt_counts, max_exposure, cash,
                   open_position)
    return BacktestResult(trades_df, fills_df, equity, stats, blocked,
                          open_position)


def _stats(trades, equity, cfg, rt_counts, max_exposure, cash, open_pos):
    final = float(equity.iloc[-1]) if len(equity) else cfg.initial_equity
    dd = float((equity / equity.cummax() - 1).min()) if len(equity) else 0.0
    out = {
        "final_equity": final,
        "net_pnl": final - cfg.initial_equity,
        "n_trades": int(len(trades)),
        "fees_total": float(trades["fees"].sum()) if len(trades) else 0.0,
        "total_r": float(trades["r_multiple"].sum()) if len(trades) else 0.0,
        "win_rate": float((trades["net_pnl"] > 0).mean()) if len(trades)
        else None,
        "avg_r": float(trades["r_multiple"].mean()) if len(trades) else None,
        "max_drawdown": dd,
        "max_exposure_frac": float(max_exposure),
        "rt_per_month": dict(sorted(rt_counts.items())),
        "rt_over_target_months": int(sum(
            1 for v in rt_counts.values() if v > cfg.rt_target_month)),
    }
    for s, name in ((1, "long"), (-1, "short")):
        sub = trades[trades["side"] == s] if len(trades) else trades
        out[f"{name}_n"] = int(len(sub))
        out[f"{name}_avg_r"] = float(sub["r_multiple"].mean()) \
            if len(sub) else None
        out[f"{name}_net_pnl"] = float(sub["net_pnl"].sum()) \
            if len(sub) else 0.0
    return out


def candidate_trade(bars: pd.DataFrame, decision_time, side: int,
                   config: Book6Config | None = None,
                   sigma24_har: float = np.nan, atr: float = np.nan):
    """Run ONE candidate trade through the real exit policy (the meta-
    label definition: 'did this exact trade finish positive after
    fees?'). No cooldown/breaker/budget context — pure exit policy.
    Returns the trade dict plus win in {0,1}, or None if side==0 or
    the entry cannot fill."""
    if side == 0:
        return None
    cfg = replace(config or Book6Config(), force_close_end=True)
    t = pd.Timestamp(decision_time)
    dec = pd.DataFrame({"side": [side]}, index=[t])
    aux = pd.DataFrame({"sigma24_har": [sigma24_har], "atr": [atr]},
                       index=[t])
    res = run_backtest(bars, dec, cfg, aux=aux)
    if res.trades.empty:
        return None
    out = res.trades.iloc[0].to_dict()
    out["win"] = int(out["net_pnl"] > 0)
    return out

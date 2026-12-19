"""Book #6 frozen design parameters (v2.1, Kass approved 2026-12-18).

Every number here comes from the design report
(goals/.../files/next-model-design-2026-12-18/index.html) or the stage-2
task spec. Changing a value is a new trial — record it in the trial
ledger (book6.cpcv.TrialLedger), never silently.
"""
from __future__ import annotations

from dataclasses import dataclass

# 25 core features (design: "The eyes: 25 features"). Order is stable;
# models must reference by name, never by position.
FEATURES_CORE = (
    # Trend — Kass's Heikin-Ashi structure, 6h and 1d
    "ha6_run", "ha6_body", "ha6_flips24",
    "ha1d_run", "ha1d_body", "ha1d_flips24",
    # Distance to EMA24/72/168 (hours) in ATR units
    "ema24_dist_atr", "ema72_dist_atr", "ema168_dist_atr",
    # Donchian-72 position, Kaufman efficiency ratio 24h/72h
    "donchian72_pos", "er24", "er72",
    # Volatility-normalized returns 1/4/24/72h
    "ret1_volnorm", "ret4_volnorm", "ret24_volnorm", "ret72_volnorm",
    # RSI on 6h and 1d closes
    "rsi6h", "rsi1d",
    # Realized-vol percentiles (24h/168h) and their ratio
    "rv24_pct", "rv168_pct", "rv_ratio",
    # Can this move pay for itself? ATR% / fee-per-side
    "atr_over_fee",
    # Participation: volume z vs same hour-of-week
    "vol_z_how",
    # Calendar cycle (hour-of-week), mostly for gating
    "cal_sin", "cal_cos",
)

# +2 gated: Deribit DVOL (options-implied vol). NA until/unless the
# source earns its place in validation; never backfilled or faked.
FEATURES_GATED = ("dvol_z", "dvol_chg_24h")

DECISION_HOURS_UTC = (0, 6, 12, 18)
DESIGN_START = "2018-01-01"      # design: Coinbase 1h from 2018
LOCKBOX_MONTHS = 6               # last 6 months, read once per version
MAX_TRIALS = 150                 # hard stop for this design family


@dataclass(frozen=True)
class Book6Config:
    fee: float = 0.0015               # c, per side (0.15%)
    r_floor: float = 0.02             # 1R = max(sigma24 HAR, 2%)
    risk_per_r: float = 0.005         # risk 0.5% of equity per 1R
    be_offset: float = 0.0030         # at +1R stop -> entry +/- 0.30%
    trail_atr_mult: float = 2.0       # past +2R trail at 2xATR(14,1h)
    pyramid_levels_r: tuple = (1.0, 2.0)  # add tranches at +1R, +2R
    max_exposure: float = 0.75        # cap 75% of equity notional
    stale_hours: float = 96.0         # 96h and < +0.5R -> out
    stale_r: float = 0.5
    cooldown_hours: float = 12.0      # same-side after a stop-out
    breaker_n: int = 3                # 3 stop-outs in 72h ...
    breaker_window_h: float = 72.0
    breaker_pause_h: float = 24.0     # ... -> 24h pause
    rt_target_month: int = 8          # turnover target (tracked)
    rt_hard_cap_month: int = 15       # turnover hard cap (enforced)
    initial_equity: float = 100_000.0
    har_weights: tuple = (0.5, 0.3, 0.2)  # daily/weekly/monthly RV proxy
    allow_shorts: bool = True         # pre-declared OFF if validation says so
    force_close_end: bool = False
    # Challenger-batch-1 sigma-cutting exit (2026-12-18 pre-registration
    # in book6.challenger1): None = seated spec (no partial). When set,
    # partial_frac of the CURRENT quantity is sold once, the first bar
    # whose favorable extreme reaches +partial_take_r R without the
    # stop being touched that bar (pessimistic ordering unchanged).
    partial_take_r: float | None = None
    partial_frac: float = 0.5
    # Shorts add-on (2026-12-18 pre-registration in
    # book6.challenger_shorts): asymmetric short handling. Defaults =
    # seated symmetric behavior. short_size_frac scales short qty and
    # pyramid tranche notional; risk_dollars (the R denominator) stays
    # the full unit, so a half-size short's r_multiple is in full-risk
    # units and totals mix correctly. short_trail_atr_mult /
    # short_stale_hours override trail width / stale horizon for
    # shorts only when set.
    short_size_frac: float = 1.0
    short_trail_atr_mult: float | None = None
    short_stale_hours: float | None = None

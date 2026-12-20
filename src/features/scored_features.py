"""The matrix-v3 scored-indicator frame (the "scored102" feature
set): the 90 computable AZ + main-chart indicator series, each
converted to a trailing-4,320-bar percentile score (0-100, oriented
per Kass's bullish/bearish guide), plus the 4 family composites
(master / trend / momentum / volume) -- 94 feature columns.

Construction is the matrix builders' own code path
(scripts/build_timeseries_matrix_v3.py: build_series /
ranked_quantity / rolling_scores) -- no re-implementation -- ported
from the full-indicator stacker study builder
(scripts/build_full_indicator_stacker.py phase_build, Arm B), whose
fresh-build causality was verified under the v5.1 standard
(truncation rebuilds + a brute-force second method). Every score at
row p reads only candles up to p: ranked quantities are causal
series and rolling_scores windows END at the scored row.

LAB provenance: this module exists so the Training Lab can hold --
and nightly can grade -- a champion trained on the scored set
(run 64, crowned lab stacker Champion #2 on 2026-10-25). The
production feature path (technical_indicators.py, 21 features) is
untouched, and the live loop never imports this module: the
driver's seat runs the production stacker.
"""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

_spec = importlib.util.spec_from_file_location(
    "matrix_v3_builder", ROOT / "scripts" / "build_timeseries_matrix_v3.py")
_b3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_b3)

WINDOW = _b3.WINDOW  # 4320 trailing bars (180 days of hourly candles)
V2_CSV = ROOT / "data" / "timeseries_matrix" / "btc_usd_1h_matrix_v2.csv"
COMPOSITES = ["score_master", "score_trend", "score_momentum",
              "score_volume"]


def raw90_columns() -> list[str]:
    """The canonical 90 indicator columns of the matrix-v2 set, in
    file order (59 AZ raw + 31 main-chart) -- the same derivation the
    study used, so a frame built here lines up column-for-column
    with the artifacts the study trained."""
    with open(V2_CSV) as fh:
        header = next(csv.reader(fh))
    cols = [c for c in header if c in _b3.SPEC]
    assert len(cols) == 90, len(cols)
    return cols


def scored_columns() -> list[str]:
    """The full scored102 column list: 4 composites + the 90 scored
    series, in the study's arm-B order."""
    return COMPOSITES + raw90_columns()


def _bad_mask(qa: np.ndarray) -> np.ndarray:
    return np.isnan(qa) | np.isinf(qa)


def _scored_positions(qa_map: dict[str, np.ndarray],
                      n: int) -> np.ndarray:
    """First scored position: last indicator warmup + one full window.

    Tail fallback (2026-12-19): maintenance flat zero-volume candles
    made Ease of Movement NaN at the very tail, so last_bad + WINDOW
    ran past the end of the frame and NO position was scored -- the
    whole frame crashed. Bad values inside the final window are
    outage rows, not warmup: ignore them for the warmup rule (their
    scores come out NaN via _rolling_scores_nan) instead of letting
    them poison every position.
    """
    p0 = WINDOW - 1
    for qa in qa_map.values():
        isn = _bad_mask(qa)
        last_bad = int(np.max(np.nonzero(isn))) if isn.any() else -1
        p0 = max(p0, last_bad + WINDOW)
    if p0 < n:
        return np.arange(p0, n)
    p0 = WINDOW - 1
    for qa in qa_map.values():
        isn = _bad_mask(qa)
        isn[max(0, n - WINDOW):] = False  # final-window outage rows
        last_bad = int(np.max(np.nonzero(isn))) if isn.any() else -1
        p0 = max(p0, last_bad + WINDOW)
    return np.arange(p0, n)


def _rolling_scores_nan(q: np.ndarray, positions: np.ndarray,
                        window: int = WINDOW) -> np.ndarray:
    """Midrank percentile scores, NaN-aware.

    Identical to _b3.rolling_scores on clean data. A bad (NaN/inf)
    ranked value scores NaN -- blank, never faked -- and bad values
    are excluded from other rows' windows, which rank among the
    valid values present.
    """
    from bisect import bisect_left, bisect_right, insort

    def valid(v: float) -> bool:
        return np.isfinite(v)

    start = int(positions[0]) - window + 1
    win = sorted(v for v in q[start:int(positions[0]) + 1].tolist()
                 if valid(v))
    out = np.full(len(positions), np.nan)
    prev = int(positions[0])
    for i, p in enumerate(positions):
        p = int(p)
        for j in range(prev + 1, p + 1):
            old = q[j - window]
            if valid(old):
                del win[bisect_left(win, old)]
            if valid(q[j]):
                insort(win, q[j])
        v = q[p]
        if valid(v) and len(win) >= 2:
            nl = bisect_left(win, v)
            ne = bisect_right(win, v) - nl
            r = nl + (ne + 1) / 2.0
            out[i] = 100.0 * (r - 1.0) / (len(win) - 1.0)
        prev = p
    return out


def build_scored_frame(df: pd.DataFrame,
                       names: list[str] | None = None
                       ) -> tuple[pd.DataFrame, list[str]]:
    """Build the scored frame over a raw OHLCV frame (as produced by
    fetch_klines / the study's raw snapshot). Returns (frame, cols):
    the frame is indexed exactly like `df`, with NaN on every row
    before the scored region opens (the last indicator's warmup plus
    one full trailing window must exist first). `names` restricts
    the scored series (tests / partial builds); the default is the
    full 90, which yields exactly scored_columns()."""
    names = list(names) if names is not None else raw90_columns()
    feat = _b3.build_series(df)
    close = df["close"]
    qa_map: dict[str, np.ndarray] = {}
    for name in names:
        q = _b3.ranked_quantity(name, feat, close)
        qa_map[name] = q.to_numpy(float)
    positions = _scored_positions(qa_map, len(df))
    if len(positions) == 0:
        raise ValueError(
            f"scored frame needs more history: {len(df)} rows leave "
            f"no fully-warmed position (window {WINDOW})")
    scores: dict[str, np.ndarray] = {}
    for name in names:
        qa = qa_map[name]
        lo = max(0, int(positions[0]) - WINDOW + 1)
        if _bad_mask(qa[lo:]).any():
            s = _rolling_scores_nan(qa, positions)
        else:
            s = _b3.rolling_scores(qa, positions)
        if _b3.SPEC[name][2] == "FLIP":
            s = 100.0 - s
        finite = s[np.isfinite(s)]
        assert len(finite) == 0 or \
            (finite.min() >= 0.0 and finite.max() <= 100.0), name
        scores[name] = s
    fam_members: dict[str, list[str]] = {"trend": [], "momentum": [],
                                         "volume": []}
    for name in names:
        fam = _b3.SPEC[name][3]
        if fam:
            fam_members[fam].append(name)
    # nanmean: one outage-NaN member must not blank the composite;
    # on clean data this is exactly np.mean.
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        fam_scores = {f: np.nanmean([scores[n] for n in ms], axis=0)
                      for f, ms in fam_members.items() if ms}
        master = np.nanmean([fam_scores[f] for f in
                             ("trend", "momentum", "volume")
                             if f in fam_scores], axis=0)
    comp_values = {"score_master": master,
                   "score_trend": fam_scores.get("trend"),
                   "score_momentum": fam_scores.get("momentum"),
                   "score_volume": fam_scores.get("volume")}
    cols = [c for c in COMPOSITES if comp_values[c] is not None] + names
    frame = pd.DataFrame(index=df.index)
    for cname in cols:
        arr = (comp_values[cname] if cname in comp_values
               else scores[cname])
        full = np.full(len(df), np.nan)
        full[positions] = arr
        frame[cname] = full
    return frame[cols], cols

"""Book #6 seated meta gatekeeper (provisional, Kass ruling 2026-12-18).

Trained ONCE on the full pre-lockbox dev set (2018-01-01 to lockbox
start 2026-06-19) exactly per stage-4 spec: candidate labels simulated
through the real exit policy net of fees, ridge logistic + ExtraTrees
5-seed bags, Platt calibration on purged inner OOF, threshold =
max(p_break + 0.04, 88th pct of calibrated OOF q) = pre-declared 12%
coverage. G1 FAILED (DSR ~0.74 < 0.95); Kass seated it provisional
anyway 2026-12-18 23:11 EST — recorded in seat.json, proof meter and
luck line stay honest. Shorts OFF in v1 by the pre-declared rule
(CPCV short expectancy -0.147R <= 0): variant A+meta-longonly.
"""
from __future__ import annotations

import numpy as np

from book6 import meta
from book6.config import FEATURES_CORE, FEATURES_GATED

FEATURE_ORDER = list(FEATURES_CORE) + list(FEATURES_GATED)


class SeatedGate:
    """Picklable predict_q(row_dict) wrapper around a fitted gate."""

    def __init__(self, gate: dict, feature_order=FEATURE_ORDER):
        self.gate = gate
        self.feature_order = list(feature_order)

    def predict_q(self, row: dict) -> float:
        x = [np.nan if row.get(c) is None else float(row[c])
             for c in self.feature_order]
        x.append(1.0 if np.isnan(x[self.feature_order.index("dvol_z")])
                 else 0.0)  # dvol_missing indicator (stage-4 spec)
        return float(meta.predict_gate(self.gate, np.array([x]))[0])

# Book #6 — data, backtester, CPCV harness (stage 2)

Built 2026-12-18 under Kass's approval of design v2.1
(`goals/tradingagent-muse-learning-trading-bot/files/next-model-design-2026-12-18/`).
Isolated package: imports nothing from the five live books, modifies no
existing code path, seat, feed, or production/Actions config. Paper only.

## Modules

- `config.py` — frozen design parameters + the 25 core / 2 gated feature
  names. Changing a value is a new trial; record it in the trial ledger.
- `data.py` — Coinbase BTC-USD 1h history (chunk client reused from
  `src/data/market_data.py`, lazy import) + Deribit DVOL (free public
  API). Own cache under `data/book6/` with a manifest.
- `features.py` — 25 core + 2 gated features on the 6h decision clock
  (00/06/12/18 UTC), causal by construction, plus `aux_*` execution
  inputs (close, ATR, HAR sigma, R fraction).
- `backtester.py` — signal-agnostic execution of the design exit policy.
- `cpcv.py` — 12-group k=2 CPCV (66 splits, 11 paths), purge 20 /
  embargo 28 decision bars, trial ledger (hard stop 150), shuffled-label
  null, cost stress, plateau checks, deflated Sharpe.

## Data & gap policy

Longest Coinbase hourly history is cached (from 2015-07-20); the design
analysis start is 2018-01-01 (`config.DESIGN_START`) — slice at analysis
time, don't refetch. Bars sit on a complete hourly UTC grid; a missing
or corrupt hour is a gap row (OHLCV NaN, `is_gap=True`), **never**
filled or interpolated. Window features containing a gap are NaN; the
backtester takes no fill on a gap bar and skips that hour's stop check.

The last 6 months are the lockbox, read once per design version. Its
start is frozen in `data/book6/manifest.json` at first build so data
extensions cannot move the boundary. DVOL begins in 2021; before that
the gated features are NA, never backfilled.

Refresh: `PYTHONPATH=src .venv/bin/python -m book6.data fetch`
(only closed bars are cached; the still-forming hour is excluded).

## Execution semantics (test-pinned)

Decision at T fills at the open of the bar starting at T. Hourly stop
checks with pessimistic same-bar ordering (stop beats profit levels;
ratchets earned in a bar apply from the next bar). Gap-through-stop
fills at the open. 1R = max(σ24h HAR proxy, 2%); risk 0.5% of equity
per 1R (25% tranche at R=2%). BE+0.30% stop at +1R; 2×ATR trail past
+2R; pyramid tranches only at 6h boundaries when marked ≥ +1R/+2R,
capped at 75% marked exposure; stale exit 96h & < +0.5R at next open;
12h same-side cooldown after a stop-out; 3 stop-outs/72h → 24h pause;
≤15 round trips/month enforced (8/month target tracked). Fees
`c = 0.15%/side` default on every fill. Signals while in a position are
ignored (no flips). Blocked signals are counted by reason.

Judgment calls where the design was ambiguous (all parameters):
pyramid adds are decision-clock fills (next-open), not intrabar trigger
fills; HAR σ is a fixed-weight (0.5/0.3/0.2) realized-vol proxy, not a
fitted regression; "stop-out" = stop exit with gross loss (BE/trailing
profitable stops don't trigger cooldown/breaker); exposure cap is
marked-to-market net of the add's fee.

## Tests

`tests/test_book6_{data,features,backtester,cpcv}.py` — written before
the implementation, hand-computed pins, leak tests (garble-the-future,
truncation, fill-bar exclusion). They caught a real leak during the
build: daily HA/RSI initially sampled the still-forming UTC day bucket.

## Stage 3 entry point (no-ML baseline)

```python
from book6 import data as bd, features as bf, backtester as bt, cpcv
bars = bd.load_bars()
manifest_lockbox = ...  # data/book6/manifest.json
dev, lockbox = bd.lockbox_split(bars[bars.index >= "2018-01-01"], lockbox_start)
feats = bf.build_features(dev, dvol=bd.load_dvol())
# rule signals -> decisions DataFrame(side in {-1,0,1}) on feats.index
# res = bt.run_backtest(dev, decisions, aux=bt.aux_from_features(feats))
# CPCV over decision-bar positions; record every run in the trial ledger
```

Nothing here trains a model, touches a seat, or pushes a feed.

## Stage 3 (no-ML baseline, candidate A rule alone)

- `rule.py` — pre-declared mirrored trend rule (close vs EMA24/72
  alignment, donchian72_pos top/bottom quintile, er72 >= 0.30;
  thresholds canonical, chosen before any run) + random-entry placebo
  + +/-20% plateau neighbors. Tests: `tests/test_book6_rule.py`
  (mirror symmetry, causality, boundaries).
- `stage3.py` — evaluation runner: base full-dev, CPCV 66 splits ->
  11 paths, expanding quarterly WF, cost stress 0.20/0.30%/side,
  plateau, CSCV PBO (base+neighbors x 12 groups), 200 placebos.
  Every batch recorded in `data/book6/trial_ledger.json`; results in
  `data/book6/stage3_results.json`. Dev only; lockbox sliced off
  before computation, decisions at/after lockbox start excluded.
  Run: `PYTHONPATH=src .venv/bin/python -m book6.stage3`
  (re-running appends new ledger trials — do not re-run casually).

## Stage 5 (engine + feeds + desk, shadow only)

G1 failed at stage 4, so Book #6 does not trade until Kass rules.

- `engine.py` — isolated engine: own DB `data/paper_book6.db`, state
  mirror `data/book6_state.json`, hash-pinned seat
  `models/book6_seat/seat.json` (variant parameterizable, default
  **A+meta** as designed — not long-only; mode default **shadow**:
  decisions recorded, no fills, $100k flat). Event-sourced replay
  through the graded backtester (6h clock, hourly stops), idempotent
  hourly step, conflicting bar / seat tamper = loud failure. No meta
  model was persisted at stage 4, so q is blank and A+meta paper
  entries block `no_seat_model`. Crown-following seat policy recorded
  in the seat. CLI: `PYTHONPATH=src .venv/bin/python -m book6.engine
  seed|step-cache|status`.
- `feeds.py` — `feeds/book6/{snapshot,ledger,market0,market1,vision,
  race}.json`, shapes consistent with the other books, blank-not-fake,
  bounded. Race = B6 vs simulated random-entry placebo (labeled) vs
  Book #5 Champions (read-only, rebased) vs buy-and-hold.
- Desk: `desk/book6/index.html` (phone-first, deep navy, teal B6,
  G1-failed banner, proof meter + luck line, trial ledger 28/150).
  Re-embed feeds after regenerating: `.venv/bin/python
  desk/book6/build.py`. Proposed space slug:
  `tradingagent-book6-shadow-desk` — not created yet (approval step).
- No production/Actions integration. Integration step awaiting Kass:
  rule on G1 → seat a gate (or rule-only variant) → flip mode to
  paper → wire hourly step + feed push into Actions → create desk
  space and verify rendered at phone width.

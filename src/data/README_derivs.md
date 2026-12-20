# OI / funding / basis forward collector

Launched 2026-12-19 (Kass-approved, GitHub scout section 3). Binance/Bybit
OI, basis and long/short history cap at ~30 days, so this dataset only
exists if collected forward. Binance (HTTP 451) and Bybit (HTTP 403) are
geo-blocked from this VM — verified live 2026-12-19 — so venues are
**OKX** (primary) and **Deribit** (secondary), public REST, no API keys,
stdlib only (no ccxt needed).

## Pieces

| Piece | Path |
|---|---|
| Collector | `src/data/derivs_collector.py` |
| Tests | `tests/test_derivs_collector.py` |
| Database | `data/derivs.db` (SQLite WAL; schema + series meanings in collector docstring) |
| Status / heartbeat | `data/derivs_status.json` (rewritten every run) |
| Units (durable copies) | `system/tam-derivs-collector.service`, `system/tam-derivs-collector.timer` |
| Watchdog | `system/derivs_watchdog.py`, log `data/derivs_watchdog.log` |

## Cadence

systemd timer, hourly at **:03 UTC** (3 min after the candle clock so the
closed hour is final), `Persistent=true` so a missed hour fires on boot.
Each run re-pulls a recent window per series (OI history 100h, L/S and
OI-ccy 720h, candles 300h, funding 100 events, liquidations latest 100),
so a missed hour self-heals within each endpoint's cap. Upserts are
idempotent on `(venue, series, ts)`; ts is UTC epoch seconds, hour-aligned.

Honesty rules: missing fields are skipped, never zero-filled; unconfirmed
candles are not stored; expected-but-missing hours land in the `gaps`
table with detected/resolved timestamps; nothing is interpolated.
Liquidations come from an endpoint serving only the latest ~100 events —
each run logs the oldest event seen, so cascade truncation is visible.

## Supervision / recovery after VM replacement

VM replacements wipe `/etc` (systemd units). Same pattern as the L2
collector: durable unit copies live in `system/`, and the 5-minute
`trading-agent-l2-watchdog` cron job also runs `system/derivs_watchdog.py`
each wake. If the timer is missing/inactive or the last run is >2.5h old,
the watchdog reinstalls units from `system/`, enables the timer, triggers
an immediate collector run, and verifies a fresh ok status before
reporting RECOVERED (silent) / FAILED (reported to Kass).

Health is per promised output, not run liveness: OK requires every hourly
series' newest point inside 2.25h (8.25h+2h for the 8h funding grid) and
zero step errors. A fresh run with a stale series or step errors reports
DEGRADED (never OK) and triggers one recovery run, throttled to 1/50min.

2026-12-19 outage root cause: the systemd service lacked the egress-proxy
environment the shell has, and the direct path truncated every large
chunked history response (`IncompleteRead`) while small snapshots
succeeded — `ok: true` hid a 5h-stale hourly series. The unit now loads
`EnvironmentFile=-/etc/environment` (runtime-owned; no proxy credentials
in this repo) and the collector sends gzip + chunked reads with backoff
retries. Hourly history backfills inside its ~30d cap, so the gap healed
on the first successful run; nothing was interpolated.

Manual recovery, if ever needed:

```bash
cd ~/workspace/trading-agent-muse
cp system/tam-derivs-collector.service system/tam-derivs-collector.timer /etc/systemd/system/
systemctl daemon-reload && systemctl enable --now tam-derivs-collector.timer
python3 system/derivs_watchdog.py
```

## Backfill

`python -m src.data.derivs_collector --backfill` re-runs the deep pull
(idempotent): OKX funding to inception, mark/index/ETH-BTC hourly candles
from 2019-01-01, Deribit hourly funding from 2019-01-01. OI-swap history
(~100h cap), OI-ccy and long/short (30d caps) cannot be backfilled deeper
— that is exactly what forward collection is for.

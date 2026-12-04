# TradingAgent-Muse — autonomous engine state branch

This branch is MACHINE-MANAGED. It holds the live state of the
TradingAgent-Muse paper-trading engine so GitHub Actions can run the
five books and the Training Lab with no agent (and no Muse tokens)
in the loop.

Rules:
- Single writer: GitHub Actions only (after cutover). During the shadow
  stage, the `autonomous-shadow` branch is the only one Actions writes;
  this `live-state` branch is the production seed, untouched until the
  main agent flips production mode at cutover.
- Contents are exactly the paths in `scripts/autonomous/whitelist.txt`
  on `main`: the five book DBs, training.db, live_state/seat JSONs,
  decision logs, the kline cache, the scored-frame matrix header source,
  the seat dirs and lab champion/challenger artifacts — plus `feeds/`.
- `feeds/` holds the verbatim compact.py dashboard payloads (one JSON
  per feed per desk) and `feeds/heartbeat.json`; dashboards fetch them
  client-side from raw.githubusercontent.com.
- Never edit by hand. Never commit `data/train_tmp_*.db`.

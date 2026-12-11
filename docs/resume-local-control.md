# Resume local control (escape hatch from autonomous mode)

When GitHub Actions stops being a trustworthy writer — Actions down,
the poke timer dead and unrecoverable, or the watchdog reporting
`FAILED` on live-state freshness — this machine takes the books back.
Local control means: the local loops trade again (in the local DBs)
and the local feed publisher mirrors the feeds to `live-state`, so
the desks keep working unchanged.

## The two writer regimes (never both)

| Regime | Writer of `live-state` | Poke timer | Publisher timer |
|---|---|---|---|
| Autonomous (normal) | GitHub Actions | ON (hourly) | OFF |
| Resume-local | Local publisher | OFF (by design) | ON (every 15 min) |

`system/tam-poke-watchdog.py` knows both regimes: in resume-local
mode it checks the publisher's log (`data/tam_publish_feeds.log`,
"OK published" lines) instead of the poke timer, and it will NEVER
restart the poke timer while the publisher is live — that would make
two writers. The heartbeat's `mode` field says who wrote the feeds
(`"production"`, `"shadow"`, or `"local"`).

## Setup (once, before it is ever needed)

1. Dedicated live-state checkout for the publisher (kept on
   `live-state`, never used for anything else):
   `git clone --branch live-state git@github.com:HKassem42/Trading_agent-Muse.git ~/workspace/github-backup/live-state`
2. Install the publisher units from the in-project copies:
   `sudo cp system/tam-publish.service system/tam-publish.timer /etc/systemd/system/ && sudo systemctl daemon-reload`
   Leave the timer DISABLED (`systemctl disable tam-publish.timer`).
   The watchdog reinstalls the poke units from their project copies
   when missing; it does not install the publisher units — that is a
   deliberate human step in this procedure.
3. Wire the watchdog into a schedule: extend the
   `trading-agent-l2-watchdog` cron job (every 15 min) to also run
   `system/tam-poke-watchdog.py` after the L2 check. Until that is
   done, run the watchdog by hand after any flip.

## Resuming local control

1. Confirm the failure: `python3 system/tam-poke-watchdog.py` prints
   `FAILED` and the reason (e.g. live-state heartbeat stale).
2. Stop the poke timer and make sure it stays stopped:
   `sudo systemctl stop tam-poke.timer && sudo systemctl disable tam-poke.timer`
   Verify: `systemctl is-active tam-poke.timer` prints `inactive`.
3. Make sure no Actions run is in flight: check the repo's Actions
   page, or wait for the `autonomous-state-writer` concurrency group
   to drain. Never start the publisher while an Actions run may
   still commit to `live-state`.
4. Re-enable the local loop crons (exact job ids):
   `trading-agent-live-loop`, `trading-agent-shadow-loop-champion2`,
   `trading-agent-gated-loop-book3`, `trading-agent-ha-loop-book4`,
   `trading-agent-champ-loop-book5`, `trading-agent-master-feed`
   (all every 15 min) and `trading-agent-midnight-retrain` (daily
   00:00 Detroit). The weekly deep train
   (`trading-agent-weekly-deep-train`, Sundays 03:30 Detroit) resumes
   only on the main agent's call — it is a separate, heavy job.
   The loops' old dashboard-push steps are inert after the Phase 1
   desk rework (push actions no longer store anything); the publisher
   below is what keeps the desks fresh. L2 watchdog, L2 morning
   summary, and the GitHub full backup keep running throughout.
5. One manual publish to bring `live-state` current from the local
   DBs (the publisher refuses while the poke timer is active, so
   step 2 must come first):
   `.venv/bin/python scripts/autonomous/publish_feeds_local.py --repo ~/workspace/github-backup/live-state`
   Expect `OK published`. If it prints `FAILED`, fix the cause
   before continuing — do not start the timer on a failing publish.
6. Enable the publisher timer:
   `sudo systemctl enable --now tam-publish.timer`
7. Verify within 15 minutes: `python3 system/tam-poke-watchdog.py`
   prints `OK ... local publisher active ...` and the newest book
   candle is < 2h old; the desks show fresh data. The watchdog log
   is `data/tam_poke_watchdog.log`, the publisher log is
   `data/tam_publish_feeds.log`.

## Re-flipping to Actions

1. Stop the publisher timer: `sudo systemctl stop tam-publish.timer
   && sudo systemctl disable tam-publish.timer`. Wait for any
   in-flight publish to finish (check `data/tam_publish_feeds.log`
   for its final line).
2. One final manual publish (step 5 above) so `live-state` is
   current to the last local candle.
3. Re-enable the poke timer: `sudo systemctl enable --now
   tam-poke.timer`. The next hourly poke fires a production Actions
   run.
4. Verify TWO consecutive production Actions cycles match the last
   local state to the cent (same comparison as the Stage 3 gate:
   full trades tables, equity/cash/BTC, gate decisions).
5. Only then disable the local loop crons from step 4. If the two
   cycles do not match, stay on local control and escalate — do not
   flip on a mismatch.

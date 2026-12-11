#!/bin/bash
# tam-poke.sh — hourly GitHub Actions trigger for the autonomous engine.
#
# Pushes an empty commit to automation-poke-trade every run. The trade
# workflow fires on push; the engine is idempotent per candle, so a
# poke with no new closed candle is a harmless no-op. At Detroit
# midnight (hour 00) it also pushes automation-poke-retrain: the retrain
# workflow fires on push, and its in-job Detroit-midnight guard is
# bypassed for manual triggers, so exactly one retrain lands.
#
# Runs as a systemd oneshot (tam-poke.service, hourly via tam-poke.timer).
# The poke clones live under ~/workspace/github-backup (home-persisted, so
# they survive VM replacements; the timer units are reinstalled from the
# in-project copies by system/tam-poke-watchdog.py when missing).
# Poke-branch discipline: the poke branches are frozen copies of main
# plus empty poke commits. After ANY change to main's workflow files,
# re-sync them first (git fetch origin main && git push origin
# main:automation-poke-trade main:automation-poke-retrain) — otherwise
# pushes keep running the stale workflow.
set -u
REPO_BASE=/home/hatch/workspace/github-backup
KEY=/home/hatch/.ssh/id_ed25519
export GIT_SSH_COMMAND="ssh -i $KEY -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new"
export GIT_AUTHOR_NAME="Muse Backup" GIT_AUTHOR_EMAIL="muse-backup@muse.ai"
export GIT_COMMITTER_NAME="Muse Backup" GIT_COMMITTER_EMAIL="muse-backup@muse.ai"
LOG=/home/hatch/workspace/trading-agent-muse/logs/tam-poke.log
URL=git@github.com:HKassem42/Trading_agent-Muse.git

mkdir -p "$(dirname "$LOG")"

log() {
  echo "$(date -u +%FT%TZ) $*" >> "$LOG"
}

poke_one() { # $1=branch $2=dir $3=message
  local branch="$1" dir="$2" msg="$3"
  if [ ! -d "$dir/.git" ]; then
    if ! git clone --depth 1 --single-branch --branch "$branch" "$URL" "$dir" >> "$LOG" 2>&1; then
      log "FAILED clone $branch"
      return 1
    fi
  fi
  cd "$dir" || { log "FAILED cd $dir"; return 1; }
  if ! git fetch --depth 1 origin "$branch" >> "$LOG" 2>&1; then
    log "FAILED fetch $branch"
    return 1
  fi
  git reset --hard "origin/$branch" >> "$LOG" 2>&1
  if ! git commit --allow-empty -m "$msg $(date -u +%FT%TZ)" >> "$LOG" 2>&1; then
    log "FAILED commit $branch"
    return 1
  fi
  if git push origin "HEAD:$branch" >> "$LOG" 2>&1; then
    log "OK poke $branch"
    return 0
  fi
  log "FAILED push $branch"
  return 1
}

rc=0
poke_one automation-poke-trade "$REPO_BASE/poke-trade" "poke: hourly autonomous trade run" || rc=1
if [ "$(TZ=America/Detroit date +%H)" = "00" ]; then
  poke_one automation-poke-retrain "$REPO_BASE/poke-retrain" "poke: nightly autonomous retrain" || rc=1
fi
exit "$rc"

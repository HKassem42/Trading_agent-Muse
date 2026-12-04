#!/usr/bin/env bash
# state_sync.sh — copy whitelisted state between the work tree and the
# state-branch checkout. This is the ONLY bridge between them.
#
#   state_sync.sh in  <work_root> <state_dir>   state branch  -> work tree
#   state_sync.sh out <work_root> <state_dir>   work tree     -> state branch
#
# The path list comes from whitelist.txt (required paths) and
# optional_whitelist.txt (copied only when present), both next to this
# script; override with TAM_STATE_WHITELIST / TAM_STATE_OPTIONAL.
# Nothing outside the whitelist ever crosses — in particular
# data/train_tmp_*.db junk can never reach the state branch.
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WHITELIST="${TAM_STATE_WHITELIST:-$DIR/whitelist.txt}"
OPTIONAL="${TAM_STATE_OPTIONAL:-$DIR/optional_whitelist.txt}"

if [ $# -ne 3 ]; then
  echo "usage: state_sync.sh <in|out> <work_root> <state_dir>" >&2
  exit 2
fi
ACTION="$1" WORK="$2" STATE="$3"

copy_one() { # <src> <dst>
  local src="$1" dst="$2"
  if [ -d "$src" ]; then
    mkdir -p "$dst"
    rsync -a --delete "$src"/ "$dst"/
  elif [ -f "$src" ]; then
    mkdir -p "$(dirname "$dst")"
    cp -a "$src" "$dst"
  else
    return 1
  fi
}

sync_list() { # <listfile> <required:0|1>
  local listfile="$1" required="$2" p src dst
  [ -f "$listfile" ] || return 0
  while IFS= read -r p; do
    case "$p" in ''|\#*) continue ;; esac
    if [ "$ACTION" = "in" ]; then src="$STATE/$p"; dst="$WORK/$p";
    else src="$WORK/$p"; dst="$STATE/$p"; fi
    if ! copy_one "$src" "$dst"; then
      if [ "$required" = "1" ]; then
        echo "state_sync: REQUIRED path missing: $p (looked in $src)" >&2
        exit 1
      fi
    fi
  done < "$listfile"
}

case "$ACTION" in
  in|out) sync_list "$WHITELIST" 1; sync_list "$OPTIONAL" 0 ;;
  *) echo "state_sync: unknown action '$ACTION'" >&2; exit 2 ;;
esac
echo "state_sync $ACTION complete (work=$WORK state=$STATE)"

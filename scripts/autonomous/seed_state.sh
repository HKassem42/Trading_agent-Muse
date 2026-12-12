#!/usr/bin/env bash
# seed_state.sh — build a state-branch directory from the production tree.
#
#   seed_state.sh <prod_root> <dest_dir>
#
# READ-ONLY against production: SQLite databases are copied with the
# sqlite3 .backup command from a mode=ro connection (a consistent
# snapshot even while the local loops are writing); everything else is
# a plain copy. Only whitelist.txt paths are taken. Prints a sha256
# manifest of the seeded tree at the end.
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WHITELIST="${TAM_STATE_WHITELIST:-$DIR/whitelist.txt}"
OPTIONAL="${TAM_STATE_OPTIONAL:-$DIR/optional_whitelist.txt}"

if [ $# -ne 2 ]; then
  echo "usage: seed_state.sh <prod_root> <dest_dir>" >&2
  exit 2
fi
PROD="$1" DEST="$2"
mkdir -p "$DEST"

seed_one() { # <relative path>
  local p="$1" src="$PROD/$1" dst="$DEST/$1"
  if [ -d "$src" ]; then
    mkdir -p "$dst"
    rsync -a "$src"/ "$dst"/
  elif [ -f "$src" ]; then
    mkdir -p "$(dirname "$dst")"
    case "$p" in
      *.db)
        # Consistent snapshot of a live SQLite DB, opened read-only.
        rm -f "$dst"
        sqlite3 "file:$src?mode=ro" ".backup '$dst'"
        ;;
      *) cp -a "$src" "$dst" ;;
    esac
  else
    echo "seed_state: WARNING missing in production: $p" >&2
    return 1
  fi
}

seed_list() { # <listfile> <required:0|1>
  local listfile="$1" required="$2" p
  [ -f "$listfile" ] || return 0
  while IFS= read -r p; do
    case "$p" in ''|\#*) continue ;; esac
    if ! seed_one "$p" && [ "$required" = "1" ]; then
      echo "seed_state: REQUIRED path could not be seeded: $p" >&2
      exit 1
    fi
  done < "$listfile"
}

seed_list "$WHITELIST" 1
seed_list "$OPTIONAL" 0

mkdir -p "$DEST/feeds"
echo "seed complete: $DEST"
echo "--- sha256 manifest ---"
(cd "$DEST" && find . -type f ! -path './feeds/*' -print0 | sort -z | xargs -0 sha256sum)

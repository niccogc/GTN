#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

REL_TARGET="param_time_plots_runs"

TARGET="$SCRIPT_DIR/$REL_TARGET"

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

sync_host () {
  local HOST="$1"

  local TMPDIR="$TMP/$HOST"
  mkdir -p "$TMPDIR"

  if ! ssh "$HOST" "test -d ~/GTN/$REL_TARGET"; then
    echo "Skipping $HOST: ~/GTN/$REL_TARGET not found."
    return
  fi

  echo "Fetching ~/GTN/$REL_TARGET from $HOST..."
  ssh "$HOST" "
    tar -I zstd -cf - -C ~/GTN \"$REL_TARGET\"
  " | tar -I zstd -xf - -C "$TMPDIR"

  mkdir -p "$TARGET"

  echo "Merging $REL_TARGET from $HOST..."
  rsync -a "$TMPDIR/$REL_TARGET/" "$TARGET/"
}

HOSTS="${HOSTS:-titans hpc}"
for HOST in $HOSTS; do
  sync_host "$HOST" &
done

wait
echo "Done."

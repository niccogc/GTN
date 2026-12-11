#!/usr/bin/env bash
# Zip param_time_plots_runs_gpu on the cluster, download the zip, merge it
# into the local checkout, and keep the local zip for easy transfer.
#
# Usage:
#   ./sync-param-time-plots-runs-gpu.sh
#   HOST=hpc ./sync-param-time-plots-runs-gpu.sh
#   REMOTE_DIR=~/GTN ./sync-param-time-plots-runs-gpu.sh
#
# The zip is created on the cluster so only one compressed file is transferred.
# The remote zip is removed after download. The merged local directory keeps
# existing runs; same-path files are replaced by the remote version.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

REL_TARGET="param_time_plots_runs_gpu"
HOST="${HOST:-hpc}"
REMOTE_DIR="${REMOTE_DIR:-~/GTN}"
TARGET="$SCRIPT_DIR/$REL_TARGET"
ARCHIVE="$SCRIPT_DIR/${REL_TARGET}.zip"
REMOTE_ARCHIVE="${REMOTE_DIR}/${REL_TARGET}.zip"

TMP="$(mktemp -d)"
REMOTE_ZIP_CREATED=0
cleanup() {
    rm -rf "$TMP"
    if [[ "$REMOTE_ZIP_CREATED" == "1" ]]; then
        ssh "$HOST" "rm -f ${REMOTE_DIR}/${REL_TARGET}.zip" 2>/dev/null || true
    fi
}
trap cleanup EXIT

echo "Zipping ${HOST}:${REMOTE_DIR}/${REL_TARGET}..."
ssh "$HOST" "
    set -e
    command -v zip >/dev/null || { echo 'zip is not installed on the cluster' >&2; exit 1; }
    cd $REMOTE_DIR
    rm -f ${REL_TARGET}.zip
    zip -r -q ${REL_TARGET}.zip ${REL_TARGET}
    ls -lh ${REL_TARGET}.zip
"
REMOTE_ZIP_CREATED=1

echo "Downloading ${HOST}:${REMOTE_ARCHIVE}..."
scp -o BatchMode=yes "${HOST}:${REMOTE_ARCHIVE}" "$ARCHIVE"

mkdir -p "$TMP"
echo "Extracting $ARCHIVE..."
unzip -q -o "$ARCHIVE" -d "$TMP"

STAGED="$TMP/$REL_TARGET"
if [[ ! -d "$STAGED" ]]; then
    echo "Zip did not contain $REL_TARGET" >&2
    exit 1
fi

mkdir -p "$TARGET"
echo "Merging into $TARGET..."
rsync -a "$STAGED/" "$TARGET/"

echo "Done."
echo "  merged : $TARGET"
echo "  archive: $ARCHIVE"
du -sh "$TARGET" "$ARCHIVE" 2>/dev/null || true

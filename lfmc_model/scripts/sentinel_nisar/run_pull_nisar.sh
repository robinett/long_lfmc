#!/usr/bin/env bash
# Pull NISAR GCOV HH/HV coincident with NFMD forest samples on the workstation (needs ~/.netrc for
# Earthdata), then rsync the cell table to oak over ssh (not the ~/oak sshfs mount).
# Usage: run_pull_nisar.sh
# Needs an open ssh master connection to Sherlock first:
#   ssh -o ControlMaster=yes -o ControlPath=~/.ssh/cm-%r@%h:%p -o ControlPersist=24h -fN login.sherlock.stanford.edu
# Resumable: granules already pulled are skipped; re-run to add newly published granules.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=/home/mitchhung/mamba/envs/sentinel-nisar/bin/python
CONFIG="$HERE/config_workstation.yaml"
LOCAL_DIR="$HOME/data/longlfmc/nisar"
REMOTE_HOST=login.sherlock.stanford.edu
REMOTE_DIR=/oak/stanford/groups/konings/mjh/CS230/nisar
SSH_CMD="ssh -o BatchMode=yes -o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm-%r@%h:%p -o ControlPersist=24h -o ServerAliveInterval=30"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

$SSH_CMD "$REMOTE_HOST" true || { log "ERROR: no ssh connection to $REMOTE_HOST; open the master connection first"; exit 1; }
log "ssh connection to $REMOTE_HOST ok"

"$PY" -u "$HERE/pull_nisar.py" --config "$CONFIG"

$SSH_CMD "$REMOTE_HOST" "mkdir -p $REMOTE_DIR"
log "rsync $LOCAL_DIR -> $REMOTE_HOST:$REMOTE_DIR"
rsync -a --partial --exclude '*.partial' -e "$SSH_CMD" "$LOCAL_DIR/" "$REMOTE_HOST:$REMOTE_DIR/"
log "done"

#!/usr/bin/env bash
# Write annual 375 m NetCDF files for GLASS LAI (2015-2025), MODIS LAI (2025-2026) and SAR (2016-2026)
# to local staging, rsync each finished file to oak over ssh (not the ~/oak sshfs mount), then delete
# the staged files whose size on oak matches the local copy.
# Usage: run_export_annual_nc.sh
# Needs an open ssh master connection to Sherlock first (see REMOTE_HOST / SSH_OPTS below):
#   ssh -o ControlMaster=yes -o ControlPath=~/.ssh/cm-%r@%h:%p -o ControlPersist=24h -fN login.sherlock.stanford.edu
# Resumable: finished local files are skipped and rsync only sends what is missing on oak.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=/home/mitchhung/mamba/envs/long-lfmc-sar/bin/python
GRID="$HOME/data/longlfmc/grid/epsg5070_375m_westUS_grid.nc4"
SAR_ZARR="$HOME/data/longlfmc/sar/sar_all_vars.zarr"
LAI_ZARR="$HOME/data/glass_lai/GLASS_LAI_WUS.zarr"
MODIS_LAI_ZARR="$HOME/data/modis_lai/MCD15A2H_LAI.zarr"
STAGE="$HOME/data/longlfmc/annual_nc"
LOG_DIR="$STAGE/logs"

SAR_YEARS=$(seq 2016 2026)
# LAI starts a year before SAR so the earliest SAR-era samples have a full LAI history
LAI_YEARS=$(seq 2015 2025)
# MODIS LAI stands in for GLASS (which ends 2025-12-27) over the NISAR period
MODIS_LAI_YEARS=$(seq 2025 2026)

REMOTE_HOST=login.sherlock.stanford.edu
REMOTE_ROOT=/oak/stanford/groups/konings/mjh/CS230
# BatchMode: fail instead of waiting on a password/2FA prompt nobody can answer under nohup
SSH_CMD="ssh -o BatchMode=yes -o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm-%r@%h:%p -o ControlPersist=24h -o ServerAliveInterval=30"

mkdir -p "$LOG_DIR"
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

RSYNC_PID=""
RSYNC_FILE=""
wait_rsync() {
    if [[ -n "$RSYNC_PID" ]]; then
        log "waiting for transfer of $(basename "$RSYNC_FILE") (pid $RSYNC_PID)"
        if ! wait "$RSYNC_PID"; then
            log "ERROR: rsync failed for $RSYNC_FILE, see $LOG_DIR/rsync_$(basename "$RSYNC_FILE").log"
            exit 1
        fi
        log "transfer of $(basename "$RSYNC_FILE") finished"
        RSYNC_PID=""
    fi
}

# Transfer runs in the background while the next year is being written
send() {
    local file="$1" remote_dir="$2"
    wait_rsync
    log "rsync $(basename "$file") -> $REMOTE_HOST:$remote_dir"
    rsync -a --partial --inplace -e "$SSH_CMD" "$file" "$REMOTE_HOST:$remote_dir/" \
        > "$LOG_DIR/rsync_$(basename "$file").log" 2>&1 &
    RSYNC_PID=$!
    RSYNC_FILE="$file"
}

run_dataset() {
    local dataset="$1" src="$2" subdir="$3"; shift 3
    local years="$*"
    mkdir -p "$STAGE/$subdir"
    $SSH_CMD "$REMOTE_HOST" "mkdir -p $REMOTE_ROOT/$subdir"
    for year in $years; do
        local out="$STAGE/$subdir/${subdir}_${year}.nc"
        log "$dataset $year: writing $out"
        "$PY" -u "$HERE/export_annual_nc.py" "$dataset" "$year" \
            --src "$src" --grid "$GRID" --out "$out" 2>&1 | tee "$LOG_DIR/${subdir}_${year}.log"
        send "$out" "$REMOTE_ROOT/$subdir"
    done
}

# Delete staged .nc files only when oak has a file of the same size
cleanup_staged() {
    local subdir="$1" remote_sizes local_size remote_size f n_deleted=0
    remote_sizes=$($SSH_CMD "$REMOTE_HOST" "cd $REMOTE_ROOT/$subdir && stat -c '%n %s' *.nc")
    for f in "$STAGE/$subdir"/*.nc; do
        [[ -e "$f" ]] || continue
        local_size=$(stat -c %s "$f")
        remote_size=$(awk -v n="$(basename "$f")" '$1 == n {print $2}' <<< "$remote_sizes")
        if [[ "$remote_size" == "$local_size" ]]; then
            rm -f "$f"
            n_deleted=$((n_deleted + 1))
        else
            log "WARNING: keeping $f (local $local_size bytes, oak ${remote_size:-missing})"
        fi
    done
    rmdir --ignore-fail-on-non-empty "$STAGE/$subdir"
    log "$subdir: deleted $n_deleted verified staged file(s)"
}

$SSH_CMD "$REMOTE_HOST" true || { log "ERROR: no ssh connection to $REMOTE_HOST; open the master connection first"; exit 1; }
log "ssh connection to $REMOTE_HOST ok"

run_dataset lai "$LAI_ZARR" glass_lai_375m $LAI_YEARS
run_dataset modis_lai "$MODIS_LAI_ZARR" modis_lai_375m $MODIS_LAI_YEARS
run_dataset sar "$SAR_ZARR" sar_375m $SAR_YEARS
wait_rsync

log "all transfers done; verifying sizes on oak and deleting staged files"
cleanup_staged glass_lai_375m
cleanup_staged modis_lai_375m
cleanup_staged sar_375m
log "all done; logs kept in $LOG_DIR"

#!/usr/bin/env bash
# Local (non-SLURM) SAR pipeline: daily NetCDFs -> VV and VH zarrs -> sar_all_vars.zarr
# Usage: run_sar_local.sh START_DATE END_DATE OUT_ROOT WORKERS DOWNLOAD_PROCESSES
# Resumable: finished days are skipped. Both zarr stages rebuild from the daily
# files on every run, so an interrupted write can't leave hidden gaps.

set -euo pipefail

START_DATE="$1"
END_DATE="$2"
OUT_ROOT="$3"
WORKERS="$4"
DOWNLOAD_PROCESSES="$5"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_NAME=long-lfmc-sar
TARGET_GRID="$HOME/data/longlfmc/grid/epsg5070_375m_westUS_grid.nc4"
SEARCH_WKT="$HERE/westUS_search_polygon.wkt"
FLIGHT_DIRECTION=DESCENDING
TIME_BLOCK_DAYS=16
TOKEN_FILE="$HOME/.config/long_lfmc/edl_token"
export GDAL_CACHEMAX=512

RAW_TEMPLATE="$OUT_ROOT/sar_raw_daily_{pol}"
VV_ZARR="$OUT_ROOT/sar_375m_vv.zarr"
VH_ZARR="$OUT_ROOT/sar_375m_vh.zarr"
ALL_ZARR="$OUT_ROOT/sar_all_vars.zarr"
COORD_DIR="$OUT_ROOT/sar_merge_queue_coord"
SCRATCH_ROOT="$OUT_ROOT/scratch"
LOG_DIR="$OUT_ROOT/logs"

mkdir -p "$LOG_DIR" "$SCRATCH_ROOT"
cd "$HERE"

py() {
    mamba run -n "$ENV_NAME" python -u "$@"
}

run_month() {
    local job_num="$1" chunk_start="$2" chunk_end="$3"
    local log="$LOG_DIR/download_${chunk_start}.log"
    echo "$(date '+%F %T') start ${chunk_start} to ${chunk_end}"
    if py get_sar_raw.py \
        --start_date "$chunk_start" \
        --end_date "$chunk_end" \
        --job_num "$job_num" \
        --polarization VV VH \
        --flight_direction "$FLIGHT_DIRECTION" \
        --out_dir "$RAW_TEMPLATE" \
        --target_grid "$TARGET_GRID" \
        --search_wkt_file "$SEARCH_WKT" \
        --scratch_root "$SCRATCH_ROOT" \
        --download_processes "$DOWNLOAD_PROCESSES" \
        --token_file "$TOKEN_FILE" \
        --skip_existing >"$log" 2>&1; then
        echo "$(date '+%F %T') done ${chunk_start} to ${chunk_end}"
    else
        echo "$(date '+%F %T') FAILED ${chunk_start} to ${chunk_end}, see $log"
        return 1
    fi
}

echo "=== stage 1: download and regrid, $WORKERS workers ==="
job_num=0
running=0
failed=0
chunk_start="$START_DATE"
while [[ "$(date -d "$chunk_start" +%s)" -le "$(date -d "$END_DATE" +%s)" ]]; do
    chunk_end="$(date -d "$(date -d "$chunk_start" +%Y-%m-01) + 1 month - 1 day" +%F)"
    if [[ "$(date -d "$chunk_end" +%s)" -gt "$(date -d "$END_DATE" +%s)" ]]; then
        chunk_end="$END_DATE"
    fi
    if [[ "$running" -ge "$WORKERS" ]]; then
        wait -n || failed=1
        running=$((running - 1))
    fi
    run_month "$job_num" "$chunk_start" "$chunk_end" &
    running=$((running + 1))
    job_num=$((job_num + 1))
    chunk_start="$(date -d "$chunk_end + 1 day" +%F)"
done
while [[ "$running" -gt 0 ]]; do
    wait -n || failed=1
    running=$((running - 1))
done
if [[ "$failed" -ne 0 ]]; then
    echo "Stage 1 had failures. Rerun this script to resume; zarr stages were not started."
    exit 1
fi

echo "=== stage 2: per-polarization zarrs ==="
for pol in vv vh; do
    if [[ "$pol" == "vv" ]]; then zarr_path="$VV_ZARR"; else zarr_path="$VH_ZARR"; fi
    echo "$(date '+%F %T') $pol"
    py raw_sar_to_zarr.py \
        --raw_dir "$OUT_ROOT/sar_raw_daily_$pol" \
        --out_zarr "$zarr_path" \
        --var_name "${pol}_backscatter" \
        --grid_path "$TARGET_GRID" \
        --overwrite >"$LOG_DIR/zarr_$pol.log" 2>&1
done

echo "=== stage 3: merge to sar_all_vars.zarr ==="
merge() {
    py sar_merge_to_zarr_parallel.py \
        --vh-path "$VH_ZARR" \
        --vv-path "$VV_ZARR" \
        --out "$ALL_ZARR" \
        --coord-dir "$COORD_DIR" \
        --time-block-days "$TIME_BLOCK_DAYS" \
        "$@"
}
merge --mode init --overwrite-out >"$LOG_DIR/merge_init.log" 2>&1
pids=()
for i in $(seq 1 "$WORKERS"); do
    merge --mode worker >"$LOG_DIR/merge_worker_$i.log" 2>&1 &
    pids+=("$!")
done
for pid in "${pids[@]}"; do
    wait "$pid"
done
merge --mode finalize >"$LOG_DIR/merge_finalize.log" 2>&1

echo "=== QC plots ==="
py sar_zarr_qc_plots.py \
    --zarr-path "$ALL_ZARR" \
    --out-dir "$OUT_ROOT/qc_plots" >"$LOG_DIR/qc.log" 2>&1

echo "$(date '+%F %T') pipeline complete: $ALL_ZARR"

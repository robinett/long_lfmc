#!/usr/bin/env bash
# Write annual 375 m NetCDF files for GLASS LAI (2015-2025) and SAR (2016-2026) to a local directory.
# No transfer and no deletion; see run_export_annual_nc.sh for the version that sends files to oak.
# Usage: run_export_annual_nc_local.sh
# Resumable: finished files are skipped.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=/home/mitchhung/mamba/envs/long-lfmc-sar/bin/python
GRID="$HOME/data/longlfmc/grid/epsg5070_375m_westUS_grid.nc4"
SAR_ZARR="$HOME/data/longlfmc/sar/sar_all_vars.zarr"
LAI_ZARR="$HOME/data/glass_lai/GLASS_LAI_WUS.zarr"
OUT_ROOT="$HOME/data/longlfmc/annual_nc"
LOG_DIR="$OUT_ROOT/logs"

SAR_YEARS=$(seq 2016 2026)
# LAI starts a year before SAR so the earliest SAR-era samples have a full LAI history
LAI_YEARS=$(seq 2015 2025)

mkdir -p "$LOG_DIR"
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

run_dataset() {
    local dataset="$1" src="$2" subdir="$3"; shift 3
    mkdir -p "$OUT_ROOT/$subdir"
    for year in "$@"; do
        local out="$OUT_ROOT/$subdir/${subdir}_${year}.nc"
        log "$dataset $year: writing $out"
        "$PY" -u "$HERE/export_annual_nc.py" "$dataset" "$year" \
            --src "$src" --grid "$GRID" --out "$out" 2>&1 | tee "$LOG_DIR/${subdir}_${year}.log"
    done
}

run_dataset lai "$LAI_ZARR" glass_lai_375m $LAI_YEARS
run_dataset sar "$SAR_ZARR" sar_375m $SAR_YEARS
log "all done; files in $OUT_ROOT"

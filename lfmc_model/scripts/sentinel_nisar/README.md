# Sentinel-1 → NISAR forest LFMC: runbook

Everything needed to go from the raw inputs to NISAR transfer results. Paths and settings are in
`config.yaml`; all scripts take `--config` to point at a different copy.

## 1. What this does

1. Trains `LFMCMultiSourceFusion` (`lfmc_model/models/multisource_fusion/`) to predict **forest LFMC only**
   from NFMD samples, using three branches that feed a fusion transformer:
   - **static MLP:** slope, elevation, clay, sand, canopy height, and 11 NLCD class fractions for the sample's year
   - **weather TCN:** 365 days of PRISM (8 variables), oldest day first, ending on the sample date
   - **sequence transformer:** 64 days of Sentinel-1 VV/VH, plus an acquisition mask and LAI
2. Trains with the existing trainer, `scripts/training/train_multitarget_longweather_vvvh.py`, in
   single-task mode. It uses site-based 6-fold CV plus one fit on all data.
3. Transfers each fold's model to NISAR L-band HH/HV, using the same site folds, and scores four variants
   (section 6).

Everything is on the 375 m EPSG:5070 West US grid (7631 × 6913). All dates are **Pacific calendar days**.

## 2. Who runs what, where

| Step | Where | Who | Status (2026-11-30) |
|---|---|---|---|
| Export SAR / GLASS LAI / MODIS LAI to annual NetCDF and copy to oak | Mitch's workstation | Mitch | SAR and GLASS LAI export running locally; nothing on oak yet; MODIS LAI not exported |
| Combine NFMD exports and put them on oak | workstation | Mitch | done |
| Pull NISAR coincident with NFMD (`run_pull_nisar.sh`), then copy to oak | workstation | Mitch | not run (tested on 3 granules) |
| Add PRISM years | Sherlock | someone else | only 2023 so far |
| Steps 1–4 in section 5 | Sherlock | runner | not run |

## 3. Inputs

All under `/oak/stanford/groups/konings/mjh/CS230` unless noted.

| Input | Path | Grid / time | Source and notes |
|---|---|---|---|
| PRISM | `prism_vars_viirs_grid_<year>.nc` | 375 m, daily | `ppt, tmax, tdmean, soltotal` and `*_anom` / `ppt_rolling30_anom`. Every file matching the glob is used. **New years must use this name and these 8 variables.** Chunks (1, 512, 512) |
| Sentinel-1 | `sar_375m/sar_375m_<year>.nc`, 2016–2026 | 375 m, daily, NaN on days with no acquisition | OPERA RTC-S1 gamma0 in dB, descending (~06:00 local) passes, from `data_processing/sar/`. Record runs 2016-04-14 to 2026-10-31. Variables `vv`, `vh` |
| GLASS LAI | `glass_lai_375m/glass_lai_375m_<year>.nc`, 2015–2025 | 375 m, 8-day | GLASS V60, nearest-neighbour from the MODIS 500 m grid. Smoothed and gap-filled. **Ends 2025-12-27.** Used for the Sentinel model |
| MODIS LAI | `modis_lai_375m/modis_lai_375m_<year>.nc`, 2025–2026 | 375 m, 8-day | MCD15A2H C6.1 on the same grid and dates as GLASS; not gap-filled; no QC filtering. Used only for the NISAR period |
| NFMD | `nfmd/nfmd_lfmc_samples_combined_20261006.csv` | samples | Existing oak export (all categories, 2000-01-03 to 2026-02-23) merged with the October 2026 tree pull (through 2026-10-06), de-duplicated on Sample Id (`combine_nfmd.py`). Shrub/grass/forb only run to February 2026 (not used here) |
| NFMD sites | `nfmd/site_info.csv` | | NFMD `Site_Metadata.csv` from October 2026 |
| Species mapping | `nfmd/species_to_landcover_mapping.csv` | | Copy of `trobinet/.../nfmd/species_to_landcover_mapping.csv`, unchanged |
| Static layers | `/oak/stanford/groups/konings/trobinet/long_lfmc/final_lfmc/{static,soils,canopy_height}/*_500m_epsg5070*.nc` | 500 m | Sampled at each 375 m cell centre (nearest neighbour) |
| NLCD fractions | `.../final_lfmc/nlcd/nlcd_target_grid_2000_2024.zarr` | 500 m, yearly 2000–2025 | Sample year used; 2026 uses 2025 |
| NISAR | `nisar/nisar_gcov_cells.parquet`, `nisar/nisar_gcov_granules.csv` | one row per granule-cell observation | GCOV `NISAR_L2_GCOV_PROVISIONAL_V1` HH/HV averaged over each 375 m NFMD cell, only for acquisitions coincident with NFMD samples. Made by `pull_nisar.py` (see "Pulling NISAR") |

### Producing the SAR and LAI files (workstation)

The source zarrs live only on the workstation:
- `~/data/longlfmc/sar/sar_all_vars.zarr`
- `~/data/glass_lai/GLASS_LAI_WUS.zarr`
- `~/data/modis_lai/MCD15A2H_LAI.zarr`

`export_annual_nc.py <sar|lai|modis_lai> <year>` writes one year. It writes `<out>.partial` and renames
it when complete, and skips years that already exist. Per-block progress goes to the log. Two drivers:

- `run_export_annual_nc_local.sh`: SAR and GLASS LAI into `~/data/longlfmc/annual_nc/`. Nothing goes to oak.
  This is the one currently running. Do not edit it while it runs: bash reads scripts as it executes them.
- `run_export_annual_nc.sh`: SAR, GLASS LAI and MODIS LAI.
  - Writes to the same staging directory, rsyncs each finished file to oak over ssh, then deletes staged
    files whose size on oak matches the local copy.
  - Needs an ssh master connection opened first:
    `ssh -o ControlMaster=yes -o ControlPath=~/.ssh/cm-%r@%h:%p -o ControlPersist=24h -fN login.sherlock.stanford.edu`
  - Run it with `nohup ./run_export_annual_nc.sh > ~/data/longlfmc/annual_nc_export.log 2>&1 &`.
    Years already finished by the local run are skipped and only transferred.

Never write the large files through the `~/oak` sshfs mount. Recursive scans or large writes there
leave processes stuck in uninterruptible I/O.

If the local-only run finishes first, you can add MODIS LAI and transfer by hand:
```
cd lfmc_model/scripts/sentinel_nisar
for y in 2025 2026; do
  /home/mitchhung/mamba/envs/long-lfmc-sar/bin/python -u export_annual_nc.py modis_lai $y \
    --src ~/data/modis_lai/MCD15A2H_LAI.zarr --grid ~/data/longlfmc/grid/epsg5070_375m_westUS_grid.nc4 \
    --out ~/data/longlfmc/annual_nc/modis_lai_375m/modis_lai_375m_$y.nc
done
rsync -a --partial ~/data/longlfmc/annual_nc/{sar_375m,glass_lai_375m,modis_lai_375m} \
  login.sherlock.stanford.edu:/oak/stanford/groups/konings/mjh/CS230/
```
Expected sizes: SAR about 12 GB/year (about 25 min/year to write), GLASS LAI about 1.6 GB/year, MODIS
LAI about the same.

### Pulling NISAR (workstation)

The model only uses NISAR inside a sample's 64-day input window. So only granule-cell pairs that meet
two conditions are pulled:
- the cell is a 375 m NFMD forest cell, and
- an NFMD sample at that cell falls on the acquisition's Pacific date or within the following 63 days.

Raw granules are about 34k × 35k pixels each, several TB in total, and are never downloaded.

How `pull_nisar.py` works:
1. **Samples:** it builds the forest samples the same way as `build_sample_index.py`, keeping those on or
   after `nisar.start_date`.
2. **Search:** it searches CMR for `nisar.short_names` inside `nisar.bbox` up to the last NFMD date, and
   keeps `pass_directions`. The direction is field 7 of the granule name; the default `A` is the ~06:00
   local pass, matching Sentinel-1 descending.
3. **Read:** for each coincident granule-cell pair it streams `frequencyA` `HHHH` and `HVHV` through
   earthaccess HTTP range requests, reading only pixels whose centres fall inside the cell outline (about
   1,400 pixels at 10 m). Linear gamma0 is averaged over valid pixels.
4. **Write:** to `paths.nisar_dir`:
   - `nisar_gcov_cells.parquet`: iy, ix, Pacific date, linear `hh`/`hv`, valid fractions, pixel count,
     granule, direction, start time.
   - `nisar_gcov_granules.csv`: one row per granule with cells requested, observations and status.

   Both files are checkpointed every 25 granules.
5. **Resume:** a re-run skips granules already pulled with the same cells. It retries failed granules and
   adds newly published granules, and granules that cover new NFMD cells, so re-run it after NISAR
   publishes more data or NFMD is updated.

How to run it:
- `config_workstation.yaml` overrides the NFMD, grid and output paths for the workstation; everything else
  comes from `config.yaml`.
- It needs Earthdata credentials in `~/.netrc` (`machine urs.earthdata.nasa.gov login <user> password <pass>`, mode 600).
- It uses the `sentinel-nisar` conda env (`env.yaml`).
- `run_pull_nisar.sh` runs the pull into `~/data/longlfmc/nisar/` on the workstation and does not touch
  Sherlock: `nohup ./run_pull_nisar.sh > ~/data/longlfmc/nisar_pull.log 2>&1 &`
- When it finishes, copy the directory to oak. The files are a few MB, so either route works:
  - `rsync -a --exclude '*.partial' ~/data/longlfmc/nisar/ login.sherlock.stanford.edu:/oak/stanford/groups/konings/mjh/CS230/nisar/`
  - `timeout 300 cp ~/data/longlfmc/nisar/nisar_gcov_* ~/oak/groups/konings/mjh/CS230/nisar/` (the sshfs mount)
- Scale as of 2026-11-30: 8,560 forest samples at 595 cells from 2025-10-01 to 2026-10-06; 1,671 ascending
  granules, of which 827 are coincident, giving 7,266 granule-cell pairs. A 3-granule test took about 80 s
  per granule on 8 threads, so expect about 2–3 h.
- Pulling evening passes later means adding `D` to `nisar.pass_directions` and re-running.

## 4. Sherlock setup (once)

1. **Code:** check out branch `sentinel-nisar-transfer` of this repository on Sherlock. Submit all jobs
   from `lfmc_model/scripts/sentinel_nisar/`, since the sbatch files `cd "$SLURM_SUBMIT_DIR"` and write to `logs/`.
2. **Environment:** the sbatch files source `ENV_ACTIVATE` (trobinet's `activate_lfmc_model_py312.sh`).
   That environment needs `pytorch`, `xarray`, `netcdf4`, `zarr`, `dask`, `pandas`, `pyarrow`, `pyyaml`,
   `pyproj`, `scikit-learn`, `cartopy` and `seaborn`. Likely missing: `pyyaml`, `pyarrow`, `cartopy`,
   `seaborn`. Either install them there, or build an environment from `env.yaml` (GPU build of `pytorch` on
   Sherlock) and change `ENV_ACTIVATE` in all four sbatch files. Sherlock needs no Earthdata access: NISAR
   is pulled on the workstation.
3. **Access:**
   - Read: `mjh/CS230` and `trobinet/long_lfmc/final_lfmc`.
   - Write: `paths.work_dir` (default `/oak/stanford/groups/konings/mjh/CS230/sentinel_nisar`).
   - Slurm: the `serc` partition (change `#SBATCH --partition` if needed).
4. **Before submitting**, check that these exist and that the PRISM files cover the years you expect:
   `ls /oak/stanford/groups/konings/mjh/CS230/{sar_375m,glass_lai_375m,modis_lai_375m,nfmd,nisar}`

## 5. Run order

```
cd lfmc_model/scripts/sentinel_nisar
sbatch build_inputs.sbatch                        # 1. CPU
sbatch train_sentinel.sbatch                      # 2. GPU, after 1
sbatch nisar_inputs.sbatch                        # 3. CPU, after 1 (can run alongside 2)
sbatch finetune_nisar.sbatch <run dir from step 2>  # 4. GPU, after 2 and 3
```
With dependencies: `j1=$(sbatch --parsable build_inputs.sbatch)`, then
`sbatch --dependency=afterok:$j1 train_sentinel.sbatch`, and so on.

All stages overwrite their own outputs, so any stage can be re-run on its own. The exception is the trainer,
which refuses an existing run directory: change `--run-tag` in `train_sentinel.py`'s call, or remove the old run.

### Step 1: `build_inputs.sbatch` (16 CPU, 64 GB, 12 h)
1. **`build_sample_index.py` → `<work_dir>/sample_index.parquet`**
   - Takes NFMD samples, drops `Category == Dead`, maps species to land cover with the mapping file, and
     keeps evergreen, deciduous and mixed forest.
   - Keeps LFMC between 30 and 500% and dates from 2016-01-01 to 2026-12-31.
   - Snaps each site to its 375 m cell; samples use the cell-centre lat/lon, so co-located sites share a CV site.
   - Writes one row per (cell, date, species), with repeat samples averaged.
   - Expect about 75,000 samples at 855 cells (69k evergreen, 6k deciduous; 5.5k–8.3k per year), with
     8,134 samples at 590 cells on or after 2025-10-29.
   - The log lists species missing from the mapping, which are dropped. At present that is 25 species and
     394 rows, including Jeffrey pine, sugar pine, blue oak, white oak and Pacific madrone. Add them to the
     mapping if they should count as forest.
2. **`build_site_cache.py --only static prism sar lai` → `<work_dir>/site_cache/`**
   - Writes `sites.parquet`, `static.nc`, `prism.nc`, `sar.nc` and `lai.nc`, each with dimensions (site, time).
   - Each yearly file is read once per chunk-aligned tile that contains a sample cell, in parallel
     (`extract.num_workers`). The log reports tiles read and the finite fraction for each variable.
3. **`build_dataset.py sentinel` → `<work_dir>/inputs/sentinel/`**
   - Writes the tensors the trainer loads (section 7).
   - The log shows how many samples each input removes. Watch the line
     `complete 365-day PRISM record`: a sample needs PRISM for its own year and the previous one, so
     the first PRISM year contributes no samples.

### Step 2: `train_sentinel.sbatch` (1 GPU, 64 GB, 24 h)
`train_sentinel.py` does two things:
1. Runs `generate_longweather_fold_info.py`, which writes `<work_dir>/runs/fold_info_sentinel.json`.
   It is reused if it already exists, so delete it if the sample set changes.
2. Runs the trainer with the settings in `config.yaml` → `train`:
   - `--model_family multisource_fusion --num_tasks 1`
   - Hyperparameters taken from the current model family: kernel 3, weather width 64, sequence width 128,
     static width 32, common width 64, batch size 128, learning rate 5e-4.

Output is `<work_dir>/runs/<model name>_sentinel_forest/`, containing `fold_1..6/` and `fold_9998/` (the
all-data fit). Each fold directory holds `model_epoch*.pt` (the highest epoch is the best), `norm_params.json`,
and test outputs. The last log line prints this directory.

### Step 3: `nisar_inputs.sbatch` (8 CPU, 32 GB, 4 h; needs the pulled NISAR table on oak)
1. `build_site_cache.py --only modis_lai nisar` → `site_cache/modis_lai.nc` and `site_cache/nisar.nc`
   (site, time; `hh`, `hv` in dB). For `nisar.nc`, the pulled observations from `paths.nisar_dir`:
   - are filtered to `pass_directions`, requiring `min_valid_fraction` (0.5) of the cell valid in both
     polarisations;
   - are matched to sites by (iy, ix);
   - have several acquisitions on one Pacific day averaged in linear units, then converted to dB.
2. `build_dataset.py nisar` → `<work_dir>/inputs/nisar/`. Same layout as Sentinel, but HH/HV go in the SAR
   slots and MODIS LAI in the LAI slot. Only samples whose 64-day window lies inside the NISAR record are kept.

### Step 4: `finetune_nisar.sbatch <run dir>` (1 GPU, 32 GB, 12 h)
`finetune_nisar.py`: see section 6. Output goes to `<work_dir>/finetune/<run name>/`:
- `metrics.csv` (per fold and variant: RMSE, MAE, bias, R², n)
- `metrics_pooled.csv` (all test predictions pooled)
- `predictions.csv`
- `fold_<k>_<variant>.pt`

## 6. Method details and decisions

- **NFMD dates.**
  - Most NFMD timestamps are local-midnight placeholders stored at 04–08 UTC.
  - The sample date is the Pacific calendar date of (timestamp + 3 h).
  - This puts placeholders on their intended day and keeps daytime samples on their Pacific day.
- **Input windows.** Both end on the sample date (inclusive) and run oldest to newest:
  - Weather: 365 days (`features.weather_lookback_days`).
  - Sequence: 64 days (`features.seq_window_days`).
  - The original longweather model fed newest first; this one runs forward in time so the causal TCN sees the past.
  - Each window has an `lfrac` channel: 1 for the oldest day, 0 for the sample date.
- **SAR in the sequence.**
  - `sar_co`/`sar_cross` (VV/VH or HH/HV) carry the last acquisition forward; the first days of a window are
    back-filled from its first acquisition.
  - `sar_obs` is 1 on real acquisition days.
  - Samples with no acquisition in the window are dropped. In 2023 a window typically has 5–9 Sentinel-1 acquisitions.
- **LAI.** Composites are placed at start date + 4 days and linearly interpolated to each day of the
  window. Samples with any gap at the window ends are dropped.
- **MODIS LAI scaling.** The MCD15A2H zarr stores raw counts ×10 under `scale_factor 0.1`.
  - So xarray-decoded values are raw counts, and the exporter applies another ×0.1.
  - Fill codes 249–255 are masked (> 10 after scaling).
  - After the fix, July 2023 MODIS and GLASS agree over a Colorado test area: medians 1.1 vs 1.2, r = 0.84.
- **Static features.** Nearest 500 m value at the 375 m cell centre. Fraction-like inputs (NLCD classes)
  are not standardised, matching the trainer's rule.
- **Stratifier** (used to balance batches and folds): 41 deciduous, 42 evergreen, 43 mixed, from the species mapping.
- **Folds.**
  - The trainer's site splitter makes them.
  - Training samples within 1 km of a test site are removed from that fold's training set (trainer default).
  - Fine-tuning reuses the same `fold_info.json`: NISAR samples at fold k's test sites are fold k's NISAR
    test set, and those sites are never used for fine-tuning.
- **Fine-tuning** (`config.yaml` → `finetune`). Per fold:
  - **Normalisation:** each fold's Sentinel `norm_params.json` is applied, except HH, HV and MODIS LAI,
    which are standardised with that fold's NISAR training sites.
  - **Validation split:** the remaining NISAR sites are split 80/20 by site into train and validation.
  - **Training:** early stopping on validation RMSE with patience 15 and at most 200 epochs.
  - **Variants:**
    - `zero_shot`: the Sentinel model with no training.
    - `proj_only`: only the sequence input projection is trained. Its HH/HV columns are re-initialised;
      learning rate 1e-3.
    - `finetune`: the weather and static encoders and their projections stay frozen. The input projection
      (1e-3) and the sequence encoder, fusion transformer and head (1e-4) are trained.
    - `scratch`: the same architecture trained on NISAR alone (5e-4).
- **Pass direction.** Sentinel-1 data are descending (~06:00 local). NISAR ascending is the morning pass
  (the local granule is 11:11 UTC over Mississippi, about 05:11 local). Add `D` to `nisar.pass_directions`
  to include the evening passes.

## 7. Tensor layout (`inputs/<domain>/`)

| file | shape | contents |
|---|---|---|
| `X_short.pt` | (N, 64, 5) | `sar_co, sar_cross, lai, sar_obs, lfrac` |
| `X_long.pt` | (N, 365, 9) | `ppt, tmax, tdmean, soltotal, ppt_rolling30_anom, tmax_anom, tdmean_anom, soltotal_anom, lfrac` |
| `X_static.pt` | (N, 1, 16) | `slope, elevation, clay, sand, canopy_height, barren, crops, deciduous_forest, developed, evergreen_forest, grass, mixed_forest, other, shrub, water, wetlands` |
| `Y.pt` | (N, 1, 1) | LFMC (%) |
| `source.pt` | (N,) | all 0 (in situ) |
| `stratifier.npy` | (N,) | 41/42/43 |
| `info.csv` | N rows | date, latitude, longitude (cell centre), iy, ix, site, species, landcover, site_ids, n_samples, target_value |
| `var_names.json`, `build_config.json` | | channel names; domain, SAR variables, LAI source, feature settings |

## 8. What limits the sample count

- **PRISM:** a sample needs a complete 365-day record, so it needs PRISM for its own year and the one before.
- **Sentinel-1:** starts 2016-04-14, so the first usable sequence windows end mid-June 2016. Sentinel-1B
  failed in December 2021, so revisits are sparser from 2022.
- **GLASS LAI:** ends 2025-12-27, so Sentinel samples after about late December 2025 drop out.
- **NISAR:** data start 2025-10-29. NISAR samples need an HH/HV acquisition in their 64-day window, MODIS LAI
  for the window, and 2025–2026 PRISM.

## 9. Troubleshooting

- `No yearly files match ...`: a glob in `config.yaml` points at a directory with no `<name>_<year>.nc` files.
- `kept 0/...` in `build_dataset.py`: look at the per-input lines above it. PRISM coverage is the usual cause.
- `Output directory already exists` from the trainer: see section 5.
- Earthdata `401` or login errors in `pull_nisar.py`: check `~/.netrc` on the workstation. Individual
  granule failures are warnings and are recorded as `failed: ...` in `nisar_gcov_granules.csv`. Re-running
  retries only those (and new granules).
- `FileNotFoundError ... nisar_gcov_cells.parquet` in step 3: the NISAR pull has not been copied to
  `paths.nisar_dir` yet.
- An old `.partial` file next to an output means a killed write. The next run overwrites it.
- Any PRISM year whose file has different variable names breaks `build_site_cache.py` with a `KeyError`.

## 10. Verification done so far (2026-11-30, workstation)

The smoke test used:
- A 1024×1024 crop in the Colorado Rockies: 71 cells, 2,045 samples from 2022–2023.
- Real SAR, GLASS LAI and MODIS LAI, and the real static and NLCD layers.
- Synthetic PRISM with the real file layout.
- A stand-in `nisar.nc` copied from Sentinel values for July–December 2023.

Results:
- Cached SAR and LAI series equal the source zarrs exactly.
- Windows end on the sample date, acquisitions land on the right days, and carried-forward values equal
  the last acquisition.
- The trainer completed all 6 folds plus the all-data fit on CPU.
- Fine-tuning ran on all folds, and the frozen modules were unchanged afterwards.
- The NISAR pixel reader was checked on the local GCOV granule against an exact polygon mean, and CMR
  granule parsing was checked on live search results.
- Live Earthdata test (2026-11-30):
  - The search returned 3,639 GCOV granules over the bbox (1,854 A, 1,785 D).
  - 1,071 ascending granules cover NISAR-period sample cells, giving 14,007 granule-cell pairs.
  - Streaming one granule with 44 cells took 116 s. All 44 cells were fully valid (about 1,405 pixels each),
    with HH −9.9 dB and HV −17.4 dB on average.
- `pull_nisar.py` was tested on 3 live coincident granules (21 cells):
  - All cells were valid.
  - A re-run skipped all 3 granules.
  - `nisar.nc` built from the table matches the pulled values.
- Accuracy numbers from the smoke test mean nothing (synthetic weather, 817 samples).

Not yet run at full scale: real PRISM, all 855 cells, the full NISAR pull, or GPU training. Walltime and
memory in the sbatch files are estimates.

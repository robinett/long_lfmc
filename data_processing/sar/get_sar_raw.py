import warnings
warnings.filterwarnings(
    "ignore",
    message="urllib3 v2 only supports OpenSSL 1.1.1+.*",
    module=r"urllib3(\..*)?",
)

import xarray as xr
import pandas as pd
import os
import numpy as np
import sys
import rioxarray as rxr
import asf_search as asf
from shapely.geometry import box
from pyproj import Transformer
from rioxarray.merge import merge_arrays
import glob
import matplotlib.pyplot as plt
from rasterio.enums import Resampling
from tqdm import tqdm
import shutil
from dask.diagnostics import ProgressBar
import copy
import argparse
import time
import gc
import ctypes
from collections import defaultdict
import re
import resource
import rasterio
from rasterio.warp import transform_bounds

here =os.path.dirname(os.path.abspath(__file__))
project_root = os.path.join(here, '..', '..')
sys.path.append(os.path.join(project_root, 'data_processing','shared'))

import plotting


track_re = re.compile(r"_T(?P<track>\d+)-")

def get_track(path: str) -> int:
    m = track_re.search(os.path.basename(path))
    if not m:
        raise ValueError(f"Could not parse track: {path}")
    return int(m.group("track"))

def chunkify(seq, cap):
    for i in range(0, len(seq), cap):
        yield seq[i:i+cap]

# merge_arrays allocates the full bounding box, however few files fill it
max_mosaic_pixels = 200e6

def split_by_bbox(files, max_pixels=max_mosaic_pixels):
    chunks = []
    current = []
    for f in files:
        with rasterio.open(f) as src:
            if current:
                bounds = transform_bounds(src.crs, chunk_crs, *src.bounds)
            else:
                chunk_crs, chunk_res = src.crs, src.res
                bounds = src.bounds
            if current:
                merged = (
                    min(chunk_bounds[0], bounds[0]),
                    min(chunk_bounds[1], bounds[1]),
                    max(chunk_bounds[2], bounds[2]),
                    max(chunk_bounds[3], bounds[3]),
                )
                pixels = (
                    (merged[2] - merged[0]) / chunk_res[0]
                    * (merged[3] - merged[1]) / chunk_res[1]
                )
                if pixels > max_pixels:
                    chunks.append(current)
                    current = []
                    chunk_crs, chunk_res = src.crs, src.res
                    merged = src.bounds
            else:
                merged = bounds
        current.append(f)
        chunk_bounds = merged
    chunks.append(current)
    return chunks

def process_range(
    start_date,
    end_date,
    search_wkt,
    target_grid_path,
    out_dir,
    scratch_dir,
    polarizations=("VV",),
    flight_direction="DESCENDING",
    out_var_name=None,
    skip_existing=False,
    download_processes=1,
    token_file=None,
):
    polarizations = [p.upper() for p in polarizations]
    if not set(polarizations) <= {"VV", "VH"}:
        raise ValueError(f"Unsupported polarizations: {polarizations}")
    flight_direction = flight_direction.upper()
    if flight_direction not in {"ASCENDING", "DESCENDING"}:
        raise ValueError(f"Unsupported flight direction: {flight_direction}")
    if len(polarizations) > 1 and "{pol}" not in out_dir:
        raise ValueError("out_dir must contain {pol} when processing multiple polarizations")
    if len(polarizations) > 1 and out_var_name is not None:
        raise ValueError("out_var_name only applies to a single polarization")
    session = None
    if token_file:
        with open(token_file) as f:
            session = asf.ASFSession().auth_with_token(f.read().strip())
    # lat/lon are 2D and would add uncompressed data to every daily file
    tgt_grid = xr.open_dataset(target_grid_path).drop_vars(["lat", "lon"], errors="ignore")
    for day in pd.date_range(start_date, end_date, freq='D'):
        t_day = time.time()
        print(f'Processing {day.strftime("%Y-%m-%d")}...', flush=True)
        # the search window is one Pacific calendar day, labelled with that date
        window_start = day.tz_localize('America/Los_Angeles').tz_convert('UTC')
        window_end = (day + pd.Timedelta(days=1)).tz_localize('America/Los_Angeles').tz_convert('UTC')
        out_paths = {}
        for polarization in polarizations:
            this_dir = out_dir.format(pol=polarization.lower())
            os.makedirs(this_dir, exist_ok=True)
            out_paths[polarization] = os.path.join(this_dir, f's1_{day.strftime("%Y%m%d")}.nc')
        pending = [
            p for p in polarizations
            if not (skip_existing and os.path.exists(out_paths[p]))
        ]
        if not pending:
            print(f"Skipping existing daily files for {day.strftime('%Y-%m-%d')}")
            continue
        max_tries = 10
        sleep_seconds = 60
        for attempt in range(1,max_tries+1):
            try:
                results = asf.geo_search(
                    dataset="OPERA-S1",
                    processingLevel="RTC",
                    # a list of polarizations returns each granule once per
                    # polarization; every granule carries URLs for all of them
                    polarization=pending[0],
                    flightDirection=flight_direction,
                    start=window_start.strftime('%Y-%m-%dT%H:%M:%SZ'),
                    end=window_end.strftime('%Y-%m-%dT%H:%M:%SZ'),
                    intersectsWith=search_wkt,
                )
                break  # If successful, exit the loop
            except Exception as e:
                print(f"Attempt {attempt} failed for search: {e}")
                if attempt == max_tries:
                    raise
                print(f"Retrying search in {sleep_seconds} seconds...")
                time.sleep(sleep_seconds)
        # one mask per granule is shared by both polarizations
        all_urls = []
        n_by_pol = {p: 0 for p in pending}
        n_skipped = 0
        for res in results:
            this_urls = res.properties.get("additionalUrls", []) or []
            this_mask_tif = next((u for u in this_urls if u.endswith("mask.tif")), None)
            this_pol_tifs = [
                u for p in pending for u in this_urls if u.endswith(f"_{p}.tif")
            ]
            if this_mask_tif is None or not this_pol_tifs:
                n_skipped += 1
                continue
            for p in pending:
                n_by_pol[p] += any(u.endswith(f"_{p}.tif") for u in this_pol_tifs)
            all_urls += this_pol_tifs + [this_mask_tif]
        print(f"downloading {len(all_urls)} files: {n_by_pol}, skipped {n_skipped} results missing data/mask", flush=True)
        if not all_urls:
            continue
        max_tries = 20
        sleep_seconds = 100
        t_dl = time.time()
        for attempt in range(1,max_tries+1):
            try:
                asf.download_urls(urls=all_urls,path=scratch_dir,session=session,processes=download_processes)
                break  # If successful, exit the loop
            except Exception as e:
                print(f"Attempt {attempt} failed for download: {str(e)[:300]}")
                if attempt == max_tries:
                    raise
                # remove everything for the temp file so we don't get confused
                for name in os.listdir(scratch_dir):
                    os.remove(os.path.join(scratch_dir, name))
                print(f"Retrying download in {sleep_seconds} seconds...")
                time.sleep(sleep_seconds)
        print(f"download took {time.time() - t_dl:.0f}s", flush=True)
        largest_mosaic_pixels = 0
        for polarization in pending:
            t_pol = time.time()
            tif_suffix = f"_{polarization}.tif"
            this_var_name = out_var_name or f"{polarization.lower()}_backscatter"
            out_path = out_paths[polarization]
            out_ds = tgt_grid.rename({'random_vals': this_var_name})
            out_ds[this_var_name] = xr.full_like(
                out_ds[this_var_name],
                fill_value=np.nan
            )
            # open these tifs as a single dataset
            # we just do chunk_size files at a time to keep things reasonable
            chunk_cap = 15
            #vh_files = sorted(
            #    glob.glob(os.path.join(scratch_dir, "*_VH.tif"))
            #)
            vh_files = sorted(
                glob.glob(os.path.join(scratch_dir, f"*{tif_suffix}"))
            )
            # group by track
            by_track = defaultdict(list)
            for f in vh_files:
                this_track = get_track(f)
                by_track[this_track].append(f)
            # build chunks: each chunk is only one track, max 25
            vh_chunks = []
            for track in sorted(by_track.keys()):
                files = sorted(by_track[track])
                for ch in chunkify(files, chunk_cap):
                    split = split_by_bbox(ch)
                    if len(split) > 1:
                        print(f"{polarization}: track {track} chunk of {len(ch)} files split into {len(split)} by bounding box", flush=True)
                    for sub in split:
                        vh_chunks.append((track, sub))
            #chunk_size = 10
            #vh_files = glob.glob(
            #    os.path.join(scratch_dir, '*_VH.tif')
            #)
            #vh_files = sorted(vh_files)
            #num_files = len(vh_files)
            #num_chunks = (num_files // chunk_size) + 1
            for c, (track, this_vh_files) in enumerate(
                tqdm(vh_chunks, desc="Processing Chunks")
            ):
                # skip if we are out of files
                if not this_vh_files:
                    continue
                this_mask_files = []
                for f in this_vh_files:
                    #mask_file = f.replace('_VH.tif', '_mask.tif')
                    mask_file = f.replace(tif_suffix, '_mask.tif')
                    if not os.path.exists(mask_file):
                        raise FileNotFoundError(f'Mask file not found: {mask_file}')
                    this_mask_files.append(mask_file)
                vh_das = []
                #for f in tqdm(this_vh_files, desc="Opening VH TIFs"):
                for f in this_vh_files:
                    vh_das.append(
                        rxr.open_rasterio(f, masked=True, chunks={'x': 2048, 'y': 2048})
                            .squeeze(drop=True)
                    )
                #print('merging vh arrays')
                vh_mosaic = merge_arrays(vh_das)
                largest_mosaic_pixels = max(largest_mosaic_pixels, vh_mosaic.size)
                for da in vh_das:
                    da.close()
                del vh_das
                mask_das = []
                #for f in tqdm(this_mask_files, desc="Opening Mask TIFs"):
                for f in this_mask_files:
                    mask_das.append(
                        rxr.open_rasterio(f, masked=True, chunks={'x': 2048, 'y': 2048})
                            .squeeze(drop=True)
                    )
                #print('merging mask arrays')
                #with ProgressBar(): 
                mask_mosaic = merge_arrays(mask_das)
                for da in mask_das:
                    da.close()
                del mask_das
                #print('applying mask to vh mosaic')
                # 0 is clean; 1-3 are shadow, layover and both
                valid = (mask_mosaic == 0.)
                vh_mosaic = vh_mosaic.where(valid)
                del mask_mosaic, valid
                ## plot this mosaic
                ##print('plotting vh mosaic')
                #vh_mosaic_converted = vh_mosaic.rio.reproject('EPSG:5070')
                #vh_mosaic_converted_db = 10 * np.log10(vh_mosaic_converted + 1e-10)
                ## Boolean mask of valid data
                #valid = np.isfinite(vh_mosaic_converted_db.values)
                ## Rows / columns that contain at least one valid value
                #rows = valid.any(axis=1)
                #cols = valid.any(axis=0)
                ## Bounds in coordinate space
                #xmin = float(vh_mosaic_converted_db.x.values[cols].min())
                #xmax = float(vh_mosaic_converted_db.x.values[cols].max())
                #ymin = float(vh_mosaic_converted_db.y.values[rows].min())
                #ymax = float(vh_mosaic_converted_db.y.values[rows].max())
                #bounds = [xmin, xmax, ymin, ymax]
                #plotting.plot_from_xarray(
                #    'da',
                #    vh_mosaic_converted_db,
                #    'vh_backscatter',
                #    'EPSG:5070',
                #    'EPSG:5070',
                #    f'/scratch/users/trobinet/long_lfmc/trent_datasets/sar/plots/vh_mosaic_c{c}.png',
                #    extent=bounds
                #)
                ## plot a hist if we want to see how things are looking
                #print('plotting vh histogram')
                #vh_vals = vh_mosaic.values.flatten()
                #vh_vals = vh_vals[~np.isnan(vh_vals)]
                #vh_vals_db = 10 * np.log10(vh_vals + 1e-10)
                #print(np.unique(vh_vals_db))
                ## round to the nearest 0.1
                #vh_vals_db = np.round(vh_vals_db * 10) / 10
                #idxs = np.arange(len(vh_vals_db))
                #rand_sel = np.random.choice(idxs, size=10_000, replace=False)
                #vh_vals_sel = vh_vals_db[rand_sel]
                #vh_u, vh_counts = np.unique(vh_vals_sel, return_counts=True)
                #plt.figure(figsize=(6, 4))
                #plt.bar(vh_u, vh_counts, width=1/10)
                #plt.xlabel("VH value (db)")
                #plt.ylabel("Count")
                #plt.savefig(os.path.join(
                #    '/scratch/users/trobinet/long_lfmc/trent_datasets/sar/',
                #    'plots',
                #    f"vh_histogram_{start_date.strftime('%Y%m%d')}_{end_date.strftime('%Y%m%d')}.png"
                #))
                # convert to our target grid for this day.
                #print('averaging up to target grid')
                src_crs = vh_mosaic.rio.crs
                if src_crs is None:
                    raise ValueError("vh_mosaic missing CRS before reproject_match")

                # attrs set the nodata GDAL sees: NaN for weighted, none for the mask.
                # Changing either shifts the regridded values slightly.
                vh_mask = np.isfinite(vh_mosaic).astype("float32").drop_attrs()
                if vh_mask.rio.crs is None:
                    vh_mask = vh_mask.rio.write_crs(src_crs, inplace=False)

                # zero invalid pixels in place so the zeros count toward the average
                weighted_values = vh_mosaic.values
                weighted_values[vh_mask.values == 0] = 0
                weighted = xr.DataArray(
                    weighted_values, coords=vh_mosaic.coords, dims=vh_mosaic.dims, attrs=vh_mosaic.attrs
                )
                del vh_mosaic, weighted_values
                if weighted.rio.crs is None:
                    weighted = weighted.rio.write_crs(src_crs, inplace=False)

                # GDAL's default approximate transform depends on the source extent,
                # so results would change with how files are grouped into chunks
                num = weighted.rio.reproject_match(
                    out_ds,resampling = Resampling.average,tolerance=0
                )
                del weighted
                num = num.where(num != np.finfo(np.float32).max)
                coverage = vh_mask.rio.reproject_match(
                    out_ds,resampling=Resampling.average,tolerance=0
                )
                del vh_mask
                coverage = coverage.where(coverage != np.finfo(np.float32).max)
                vh_mean = (num / coverage)
                vh_mean = vh_mean.where(coverage >= 0.75)
                vh_mean_db = 10 * np.log10(vh_mean + 1e-10)
                #plotting.plot_from_xarray(
                #    'da',
                #    vh_mean_db,
                #    'vh_backscatter',
                #    'EPSG:5070',
                #    'EPSG:5070',
                #    f'/scratch/users/trobinet/long_lfmc/trent_datasets/sar/plots/vh_mean_c{c}.png',
                #    extent=bounds
                #)
                # trim vh_mean_db to same shape as out_ds
                # add to out_ds only where valid
                # Boolean mask of valid data
                valid = (np.isfinite(vh_mean_db))
                out_ds[this_var_name] = xr.where(
                    valid,
                    vh_mean_db,
                    out_ds[this_var_name]
                )
                # without this, memory grows ~0.5 GB per chunk through the day
                del valid, num, coverage, vh_mean, vh_mean_db
                gc.collect()
                ctypes.CDLL('libc.so.6').malloc_trim(0)
                #plotting.plot_from_xarray(
                #    'ds',
                #    out_ds,
                #    'vh_backscatter',
                #    'EPSG:5070',
                #    'EPSG:5070',
                #    f'/scratch/users/trobinet/long_lfmc/trent_datasets/sar/plots/out_ds_c{c}.png',
                #    extent=None
                #)
            # save the daily .nc
            # but only save if not all empty
            valid = out_ds[this_var_name].notnull().any()
            if valid:
                comp = dict(zlib=True, complevel=4)
                encoding = {
                    var: comp
                    for var in out_ds.data_vars
                }
                # rename so an interrupted write never looks like a finished day
                tmp_path = out_path + '.tmp'
                out_ds.to_netcdf(tmp_path, encoding=encoding)
                # flush file and directory so a power cut can't leave a damaged finished day
                with open(tmp_path, 'rb') as f:
                    os.fsync(f.fileno())
                os.replace(tmp_path, out_path)
                dir_fd = os.open(os.path.dirname(out_path), os.O_RDONLY)
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)
            print(f"{polarization}: regridded {len(vh_files)} files in {time.time() - t_pol:.0f}s", flush=True)
            out_ds.close()
        # clear the scratch directory
        for name in os.listdir(scratch_dir):
            path = os.path.join(scratch_dir, name)
            shutil.rmtree(path) if os.path.isdir(path) else os.remove(path)
        peak_rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        print(
            f"finished {day.strftime('%Y-%m-%d')} in {time.time() - t_day:.0f}s, "
            f"largest mosaic {largest_mosaic_pixels / 1e6:.0f} Mpx, worker peak so far {peak_rss_gb:.2f} GB",
            flush=True,
        )



def main():
    p = argparse.ArgumentParser(
        description="Process S1 SAR mosaics to daily 500m .nc4s"
    )
    p.add_argument(
        '--start_date',
        type=str,
        required=True,
        help='Start date in YYYY-MM-DD format'
    )
    p.add_argument(
        '--end_date',
        type=str,
        required=True,
        help='End date in YYYY-MM-DD format'
    )
    p.add_argument(
        '--job_num',
        type=int,
        required=True,
        help='Job number for processing'
    )
    p.add_argument(
        '--polarization',
        type=str,
        nargs='+',
        default=['VV'],
        choices=['VV', 'VH', 'vv', 'vh'],
        help='Polarizations to download/process; a mask is shared between them'
    )
    p.add_argument(
        '--flight_direction',
        type=str,
        default='DESCENDING',
        help='Orbit direction to download/process (ASCENDING or DESCENDING)'
    )
    p.add_argument(
        '--out_dir',
        type=str,
        default=None,
        help='Output directory for daily regridded SAR NetCDF files; may contain {pol}'
    )
    p.add_argument(
        '--target_grid',
        type=str,
        default='/oak/stanford/groups/konings/trobinet/long_lfmc/trent_datasets/grid/epsg5070_500m_westUS_grid.nc4',
        help='Target grid NetCDF containing random_vals'
    )
    p.add_argument(
        '--search_wkt_file',
        type=str,
        default=None,
        help='File holding a WKT polygon to search; default is the western US bounding box'
    )
    p.add_argument(
        '--scratch_root',
        type=str,
        default='/scratch/users/trobinet/long_lfmc/trent_datasets/sar/temp',
        help='Parent directory for per-job temporary downloads'
    )
    p.add_argument(
        '--download_processes',
        type=int,
        default=1,
        help='Parallel downloads per job'
    )
    p.add_argument(
        '--token_file',
        type=str,
        default=None,
        help='File holding an Earthdata token; default relies on the session finding credentials'
    )
    p.add_argument(
        '--out_var_name',
        type=str,
        default=None,
        help='Output variable name in daily NetCDF files (default derived from polarization)'
    )
    p.add_argument(
        '--skip_existing',
        action='store_true',
        help='Skip writing days whose output NetCDF already exists'
    )
    args = p.parse_args()
    bounding_box = [
        -130.0,23,-96.5,52.0
    ]
    start_date = pd.Timestamp(args.start_date)
    end_date = pd.Timestamp(args.end_date)
    pols = [p.upper() for p in args.polarization]
    flight_direction = args.flight_direction.upper()
    out_dir = args.out_dir or '/oak/stanford/groups/konings/trobinet/long_lfmc/trent_datasets/sar/sar_raw_daily_{pol}/'
    scratch_dir = os.path.join(args.scratch_root, str(args.job_num))
    if args.search_wkt_file:
        with open(args.search_wkt_file) as f:
            search_wkt = f.read().strip()
    else:
        search_wkt = box(*bounding_box).wkt
    # remove the temp dir if it exists
    shutil.rmtree(scratch_dir, ignore_errors=True)
    # re-create scratch dir
    os.makedirs(scratch_dir)
    process_range(
        start_date,
        end_date,
        search_wkt,
        args.target_grid,
        out_dir,
        scratch_dir,
        polarizations=pols,
        flight_direction=flight_direction,
        out_var_name=args.out_var_name,
        skip_existing=args.skip_existing,
        download_processes=args.download_processes,
        token_file=args.token_file,
    )

if __name__ == "__main__":
    main()

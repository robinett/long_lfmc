#!/usr/bin/env python3
"""Extract full PRISM, SAR, LAI and static records at every 375 m cell in the sample index.

Reads each annual file once per chunk-aligned tile that contains sample cells, so the cost scales with
the number of occupied tiles rather than the number of samples. Writes to <work_dir>/site_cache/:
  sites.parquet   site, iy, ix, latitude, longitude
  prism.nc        (site, time) daily weather
  sar.nc          (site, time) daily Sentinel-1 vv/vh in dB, NaN on days without an acquisition
  lai.nc          (site, time) 8-day GLASS LAI
  modis_lai.nc    (site, time) 8-day MODIS LAI (NISAR period; run with --only modis_lai)
  nisar.nc        (site, time) daily NISAR hh/hv in dB from the pulled cell table (--only nisar)
  static.nc       (site,) terrain/soil/canopy and (site, year) NLCD fractions
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import netCDF4
import numpy as np
import pandas as pd
import xarray as xr

from common import DEFAULT_CONFIG, load_config, log, yearly_files


def tile_size(path, var):
    with netCDF4.Dataset(path) as nc:
        chunks = nc[var].chunking()
    return (256, 256) if chunks == "contiguous" else (chunks[1], chunks[2])


def read_tile(path, var_names, iy, ix, site_idx):
    """All time steps of each variable at the given cells, which all lie in one tile."""
    y0, y1, x0, x1 = iy.min(), iy.max() + 1, ix.min(), ix.max() + 1
    out = {}
    with netCDF4.Dataset(path) as nc:
        nc.set_auto_mask(False)
        for var in var_names:
            v = nc[var]
            block = v[:, y0:y1, x0:x1].astype(np.float32)
            fill = getattr(v, "_FillValue", None)
            if fill is not None and np.isfinite(fill):
                block[block == fill] = np.nan
            out[var] = block[:, iy - y0, ix - x0]
    return site_idx, out


def file_times(path):
    with netCDF4.Dataset(path) as nc:
        t = nc["time"]
        dates = netCDF4.num2date(t[:], t.units, getattr(t, "calendar", "standard"))
    return pd.DatetimeIndex([pd.Timestamp(d.isoformat()) for d in dates]).normalize()


def extract_source(name, pattern, var_names, sites, num_workers):
    files = yearly_files(pattern)
    log(f"{name}: {len(files)} yearly file(s) {sorted(files)}, vars {var_names}")
    pieces = []
    for year, path in sorted(files.items()):
        times = file_times(path)
        ty, tx = tile_size(path, var_names[0])
        tiles = sites.groupby([sites["iy"] // ty, sites["ix"] // tx])
        values = {v: np.full((len(sites), len(times)), np.nan, dtype=np.float32) for v in var_names}
        log(f"{name} {year}: {len(times)} time steps, {tiles.ngroups} occupied {ty}x{tx} tile(s)")
        with ProcessPoolExecutor(max_workers=num_workers) as pool:
            futures = [
                pool.submit(read_tile, path, var_names, g["iy"].to_numpy(), g["ix"].to_numpy(), g.index.to_numpy())
                for _, g in tiles
            ]
            for k, fut in enumerate(as_completed(futures), 1):
                site_idx, out = fut.result()
                for v in var_names:
                    values[v][site_idx, :] = out[v].T
                if k % 50 == 0 or k == len(futures):
                    log(f"{name} {year}: {k}/{len(futures)} tiles read")
        pieces.append(
            xr.Dataset(
                {v: (("site", "time"), values[v]) for v in var_names},
                coords={"site": sites.index.to_numpy(), "time": times},
            )
        )
    ds = xr.concat(pieces, dim="time")
    ds = ds.isel(time=~ds.indexes["time"].duplicated())
    for v in var_names:
        log(f"{name}: {v} finite fraction {float(np.isfinite(ds[v]).mean()):.3f}")
    return ds


def extract_static(cfg, sites, grid_x, grid_y):
    xs = xr.DataArray(grid_x[sites["ix"].to_numpy()], dims="site")
    ys = xr.DataArray(grid_y[sites["iy"].to_numpy()], dims="site")
    out = {}
    for source, var_names in cfg["features"]["static_vars"].items():
        path = cfg["paths"][source]
        ds = xr.open_zarr(path) if path.endswith(".zarr") else xr.open_dataset(path)
        for v in var_names:
            da = ds[v].sel(x=xs, y=ys, method="nearest")
            if "year" in da.dims:
                da = da.assign_coords(year=da["year"].dt.year).transpose("site", "year")
            out[v] = da.drop_vars([c for c in da.coords if c not in ("year",)]).astype(np.float32).load()
            log(f"static {source}/{v}: finite fraction {float(np.isfinite(out[v]).mean()):.3f}")
    return xr.Dataset(out).assign_coords(site=sites.index.to_numpy())


def build_nisar(cfg, sites):
    """Daily NISAR HH/HV (dB) per site from pull_nisar.py's cell table, same-day acquisitions averaged."""
    ncfg = cfg["nisar"]
    obs = pd.read_parquet(os.path.join(cfg["paths"]["nisar_dir"], "nisar_gcov_cells.parquet"))
    log(f"nisar: {len(obs):,} pulled observations")
    obs = obs[
        obs["direction"].isin(ncfg["pass_directions"])
        & (obs["hh_valid"] >= ncfg["min_valid_fraction"])
        & (obs["hv_valid"] >= ncfg["min_valid_fraction"])
    ]
    site_of = pd.Series(sites.index.to_numpy(), index=pd.MultiIndex.from_frame(sites[["iy", "ix"]]))
    obs = obs.assign(site=site_of.reindex(pd.MultiIndex.from_frame(obs[["iy", "ix"]])).to_numpy())
    obs = obs.dropna(subset=["site"]).astype({"site": np.int64})
    log(f"nisar: {len(obs):,} observations kept (directions {ncfg['pass_directions']}, "
        f"valid fraction >= {ncfg['min_valid_fraction']}) at {obs['site'].nunique():,} cells")
    daily = obs.groupby(["site", "date"])[["hh", "hv"]].mean()
    dates = daily.index.get_level_values("date")
    times = pd.date_range(dates.min(), dates.max(), freq="D")
    si = daily.index.get_level_values("site").to_numpy()
    ti = times.get_indexer(dates)
    out = {}
    for name in ["hh", "hv"]:
        arr = np.full((len(sites), len(times)), np.nan, dtype=np.float32)
        arr[si, ti] = 10.0 * np.log10(daily[name].to_numpy())
        out[name] = xr.DataArray(arr, dims=("site", "time"),
                                 attrs={"units": "dB", "long_name": f"NISAR GCOV {name.upper()} gamma0, 375 m cell mean"})
    ds = xr.Dataset(out, coords={"site": sites.index.to_numpy(), "time": times})
    ds.attrs["time_convention"] = "Pacific (America/Los_Angeles) calendar day of acquisition"
    return ds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--only", nargs="+", choices=["static", "prism", "sar", "lai", "modis_lai", "nisar"],
                        default=["static", "prism", "sar", "lai"])
    args = parser.parse_args()
    cfg = load_config(args.config)
    paths = cfg["paths"]
    workers = cfg["extract"]["num_workers"]

    index = pd.read_parquet(os.path.join(paths["work_dir"], "sample_index.parquet"))
    sites = (
        index[["iy", "ix", "latitude", "longitude"]]
        .drop_duplicates(["iy", "ix"])
        .sort_values(["iy", "ix"])
        .reset_index(drop=True)
    )
    sites.index.name = "site"
    cache_dir = os.path.join(paths["work_dir"], "site_cache")
    os.makedirs(cache_dir, exist_ok=True)
    sites.reset_index().to_parquet(os.path.join(cache_dir, "sites.parquet"), index=False)
    log(f"{len(sites):,} cells from {len(index):,} samples")

    sar_path = next(iter(yearly_files(paths["sar_glob"]).values()))
    with netCDF4.Dataset(sar_path) as nc:
        grid_x, grid_y = nc["x"][:].data, nc["y"][:].data

    sources = {
        "prism": (paths["prism_glob"], cfg["features"]["prism_vars"]),
        "sar": (paths["sar_glob"], ["vv", "vh"]),
        "lai": (paths["lai_glob"], ["LAI"]),
        "modis_lai": (paths["modis_lai_glob"], ["LAI"]),
    }
    for name in args.only:
        out_path = os.path.join(cache_dir, f"{name}.nc")
        if name == "static":
            ds = extract_static(cfg, sites, grid_x, grid_y)
        elif name == "nisar":
            ds = build_nisar(cfg, sites)
        else:
            ds = extract_source(name, *sources[name], sites, workers)
        ds.to_netcdf(out_path + ".partial")
        os.replace(out_path + ".partial", out_path)
        log(f"wrote {out_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Write one calendar year of Sentinel-1 SAR, GLASS LAI or MODIS LAI as a NetCDF4 file on the 375 m grid.

SAR is already on the 375 m EPSG:5070 grid and is copied as-is (dB, Pacific calendar day).
LAI is nearest-neighbour resampled from its EPSG:4326 grid to the 375 m grid.
The file is written to <out>.partial and renamed when complete, so finished years can be skipped.
"""

import argparse
import os
import time

import netCDF4
import numpy as np
import pandas as pd
import xarray as xr

ROW_BLOCK = 512
NC_CHUNK_YX = 128
NC_CHUNK_T = {"sar": 92, "lai": 46}
LAI_SOURCES = {
    "lai": {
        "var": "LAI",
        "long_name": "GLASS leaf area index",
        "title": "GLASS V60 LAI",
    },
    # The MCD15A2H store holds raw counts x10 under scale_factor 0.1, so decoded values are raw counts and
    # need another 0.1. Not gap-filled; fill codes 249-255 (24.9-25.5 after scaling) are masked.
    "modis_lai": {
        "var": "Lai_500m",
        "extra_scale": 0.1,
        "long_name": "MODIS MCD15A2H C6.1 leaf area index (no QC filtering)",
        "title": "MODIS MCD15A2H LAI",
        "valid_max": 10.0,
    },
}
T0 = time.time()


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')} +{time.time() - T0:7.0f}s] {msg}", flush=True)


def nearest_index(coords, vals):
    """Index of the nearest cell in a regular 1-D coordinate; -1 outside the cell edges."""
    step = coords[1] - coords[0]
    idx = np.rint((vals - coords[0]) / step).astype(np.int64)
    idx[(idx < 0) | (idx >= coords.size) | ~np.isfinite(vals)] = -1
    return idx


def create_nc(path, grid, times, var_specs, chunk_t, attrs):
    nc = netCDF4.Dataset(path, "w", format="NETCDF4")
    nc.setncatts(attrs)
    nc.createDimension("time", len(times))
    nc.createDimension("y", grid.sizes["y"])
    nc.createDimension("x", grid.sizes["x"])

    t = nc.createVariable("time", "i4", ("time",))
    t.units = f"days since {times[0]:%Y-%m-%d}"
    t.calendar = "proleptic_gregorian"
    t[:] = (times - times[0]).days.to_numpy()
    for dim in ["y", "x"]:
        v = nc.createVariable(dim, "f8", (dim,))
        v.units = "m"
        v.standard_name = f"projection_{dim}_coordinate"
        v[:] = grid[dim].values

    crs = nc.createVariable("spatial_ref", "i4")
    crs.setncatts(grid["spatial_ref"].attrs)

    chunks = (min(chunk_t, len(times)), NC_CHUNK_YX, NC_CHUNK_YX)
    for name, var_attrs in var_specs.items():
        v = nc.createVariable(
            name, "f4", ("time", "y", "x"),
            zlib=True, complevel=2, shuffle=True, chunksizes=chunks, fill_value=np.float32(np.nan),
        )
        v.setncatts({**var_attrs, "grid_mapping": "spatial_ref"})
    return nc


def export_sar(src, grid, year, out_path):
    ds = xr.open_zarr(src)
    ds = ds.sel(time=slice(f"{year}-01-01", f"{year}-12-31"))
    times = pd.DatetimeIndex(ds.time.values)
    if len(times) == 0:
        raise ValueError(f"No SAR time steps in {year}")
    if not (np.array_equal(ds.x.values, grid.x.values) and np.array_equal(ds.y.values, grid.y.values)):
        raise ValueError("SAR zarr x/y do not match the 375 m grid")
    log(f"SAR {year}: {len(times)} days, {times[0]:%Y-%m-%d} to {times[-1]:%Y-%m-%d}")

    var_specs = {
        pol: {
            "long_name": f"Sentinel-1 OPERA RTC gamma0 {pol.upper()} backscatter",
            "units": "dB",
        }
        for pol in ["vv", "vh"]
    }
    attrs = {
        "title": f"Sentinel-1 VV/VH backscatter on the 375 m EPSG:5070 grid, {year}",
        "source": os.path.abspath(src),
        "time_convention": "Pacific (America/Los_Angeles) calendar day of acquisition",
        "Conventions": "CF-1.8",
    }
    nc = create_nc(out_path, grid, times, var_specs, NC_CHUNK_T["sar"], attrs)
    try:
        n_blocks = int(np.ceil(grid.sizes["y"] / ROW_BLOCK))
        for b, y0 in enumerate(range(0, grid.sizes["y"], ROW_BLOCK)):
            y1 = min(y0 + ROW_BLOCK, grid.sizes["y"])
            for pol in ["vv", "vh"]:
                block = ds[pol].isel(y=slice(y0, y1)).values.astype(np.float32)
                nc[pol][:, y0:y1, :] = block
            log(f"SAR {year}: row block {b + 1}/{n_blocks} (y {y0}-{y1}) written, "
                f"valid fraction {np.isfinite(block).mean():.3f} (vh)")
    finally:
        nc.close()


def export_lai(dataset, src, grid, year, out_path):
    spec = LAI_SOURCES[dataset]
    ds = xr.open_zarr(src)
    lai = ds[spec["var"]].sel(time=slice(f"{year}-01-01", f"{year}-12-31"))
    times = pd.DatetimeIndex(lai.time.values)
    if len(times) == 0:
        raise ValueError(f"No LAI time steps in {year}")
    log(f"LAI {year}: {len(times)} composites, {times[0]:%Y-%m-%d} to {times[-1]:%Y-%m-%d}")

    src_lat = lai.lat.values
    src_lon = lai.lon.values
    var_specs = {
        "LAI": {
            "long_name": spec["long_name"],
            "units": "m2 m-2",
            "resampling": "nearest neighbour from EPSG:4326 MODIS 500 m grid to 375 m cell centres",
        }
    }
    attrs = {
        "title": f"{spec['title']} on the 375 m EPSG:5070 grid, {year}",
        "source": os.path.abspath(src),
        "time_convention": "8-day composite start date",
        "Conventions": "CF-1.8",
    }
    nc = create_nc(out_path, grid, times, var_specs, NC_CHUNK_T["lai"], attrs)
    try:
        n_blocks = int(np.ceil(grid.sizes["y"] / ROW_BLOCK))
        for b, y0 in enumerate(range(0, grid.sizes["y"], ROW_BLOCK)):
            y1 = min(y0 + ROW_BLOCK, grid.sizes["y"])
            iy = nearest_index(src_lat, grid["lat"].values[y0:y1])
            ix = nearest_index(src_lon, grid["lon"].values[y0:y1])
            inside = (iy >= 0) & (ix >= 0)
            out = np.full((len(times), y1 - y0, grid.sizes["x"]), np.nan, dtype=np.float32)
            if inside.any():
                r0, r1 = iy[inside].min(), iy[inside].max() + 1
                c0, c1 = ix[inside].min(), ix[inside].max() + 1
                window = lai.isel(lat=slice(r0, r1), lon=slice(c0, c1)).values.astype(np.float32)
                out[:, inside] = window[:, iy[inside] - r0, ix[inside] - c0]
            out *= spec.get("extra_scale", 1.0)
            if "valid_max" in spec:
                out[out > spec["valid_max"]] = np.nan
            nc["LAI"][:, y0:y1, :] = out
            log(f"LAI {year}: row block {b + 1}/{n_blocks} (y {y0}-{y1}) written, "
                f"valid fraction {np.isfinite(out).mean():.3f}")
    finally:
        nc.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["sar", *LAI_SOURCES])
    parser.add_argument("year", type=int)
    parser.add_argument("--src", required=True, help="Source zarr store")
    parser.add_argument("--grid", required=True, help="375 m grid NetCDF with x, y, lat, lon, spatial_ref")
    parser.add_argument("--out", required=True, help="Output .nc path")
    args = parser.parse_args()

    if os.path.exists(args.out):
        log(f"{args.out} exists, skipping")
        return
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    partial = args.out + ".partial"
    grid = xr.open_dataset(args.grid)[["spatial_ref", "lat", "lon"]].load()

    log(f"Writing {args.dataset} {args.year} -> {partial}")
    if args.dataset == "sar":
        export_sar(args.src, grid, args.year, partial)
    else:
        export_lai(args.dataset, args.src, grid, args.year, partial)
    os.replace(partial, args.out)
    log(f"Done: {args.out} ({os.path.getsize(args.out) / 1e9:.1f} GB)")


if __name__ == "__main__":
    main()

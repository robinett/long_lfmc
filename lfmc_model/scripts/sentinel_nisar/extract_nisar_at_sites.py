#!/usr/bin/env python3
"""NISAR GCOV HH/HV backscatter at every 375 m sample cell, streamed from Earthdata.

For each granule covering a sample cell, only the pixels inside that cell are read (HTTP range
requests through earthaccess), averaged in linear gamma0 and converted to dB. Multiple acquisitions of
a cell on one Pacific calendar day are averaged. Needs Earthdata credentials (~/.netrc or
EARTHDATA_USERNAME/EARTHDATA_PASSWORD). Writes <work_dir>/site_cache/nisar.nc (site, time) and
nisar_obs.parquet with one row per granule-cell observation.
"""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import earthaccess
import h5py
import numpy as np
import pandas as pd
import shapely
import xarray as xr
from pyproj import Transformer

from common import DEFAULT_CONFIG, load_config, load_grid, log

HALF_CELL = 187.5
POLS = {"hh": "HHHH", "hv": "HVHV"}


def granule_table(granules):
    rows = []
    for g in granules:
        umm = g["umm"]
        name = umm["GranuleUR"]
        points = umm["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]["GPolygons"][0]["Boundary"]["Points"]
        rows.append({
            "granule": name,
            # GCOV names: NISAR_L2_PR_GCOV_{cycle}_{track}_{A|D}_{frame}_...
            "direction": name.split("_")[6],
            "start": pd.Timestamp(umm["TemporalExtent"]["RangeDateTime"]["BeginningDateTime"]),
            "polygon": shapely.Polygon([(p["Longitude"], p["Latitude"]) for p in points]),
            "url": next(u for u in g.data_links(access="external") if u.endswith(".h5")),
        })
    return pd.DataFrame(rows)


def read_granule(fs, url, freq, cells, grid_crs, min_valid):
    """Mean linear HH/HV over each 375 m cell (EPSG:5070 square) in this granule's UTM grid."""
    out = []
    with fs.open(url, block_size=4 * 1024 * 1024) as fobj, h5py.File(fobj, "r") as f:
        g = f[f"science/LSAR/GCOV/grids/{freq}"]
        if any(p not in g for p in POLS.values()):
            return out
        epsg = int(g["projection"].attrs["epsg_code"])
        xc, yc = g["xCoordinates"][:], g["yCoordinates"][:]
        dx, dy = xc[1] - xc[0], yc[1] - yc[0]
        to_utm = Transformer.from_crs(grid_crs, f"EPSG:{epsg}", always_xy=True)
        for cell in cells.itertuples():
            corners_x = cell.x + np.array([-HALF_CELL, HALF_CELL, HALF_CELL, -HALF_CELL])
            corners_y = cell.y + np.array([-HALF_CELL, -HALF_CELL, HALF_CELL, HALF_CELL])
            ux, uy = to_utm.transform(corners_x, corners_y)
            c0 = int(np.ceil((ux.min() - xc[0]) / dx))
            c1 = int(np.floor((ux.max() - xc[0]) / dx)) + 1
            r0 = int(np.ceil((uy.max() - yc[0]) / dy))
            r1 = int(np.floor((uy.min() - yc[0]) / dy)) + 1
            c0, r0 = max(c0, 0), max(r0, 0)
            c1, r1 = min(c1, xc.size), min(r1, yc.size)
            if c1 <= c0 or r1 <= r0:
                continue
            # the Albers cell is rotated in UTM, so keep only pixel centres inside its outline
            px, py = np.meshgrid(xc[c0:c1], yc[r0:r1])
            inside = shapely.contains_xy(shapely.Polygon(zip(ux, uy)), px, py)
            expected = (2 * HALF_CELL) ** 2 / abs(dx * dy)
            row = {"site": cell.Index}
            for name, term in POLS.items():
                block = g[term][r0:r1, c0:c1]
                valid = inside & np.isfinite(block) & (block > 0)
                row[f"{name}_valid"] = valid.sum() / expected
                row[name] = block[valid].mean() if valid.any() else np.nan
            if min(row["hh_valid"], row["hv_valid"]) >= min_valid:
                row["n_pixels"] = int(inside.sum())
                out.append(row)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    args = parser.parse_args()
    cfg = load_config(args.config)
    ncfg = cfg["nisar"]
    cache_dir = os.path.join(cfg["paths"]["work_dir"], "site_cache")

    sites = pd.read_parquet(os.path.join(cache_dir, "sites.parquet")).set_index("site")
    grid_x, grid_y, grid_crs = load_grid(cfg)
    sites["x"], sites["y"] = grid_x[sites["ix"]], grid_y[sites["iy"]]
    site_points = shapely.points(sites["longitude"], sites["latitude"])

    earthaccess.login(strategy="environment" if "EARTHDATA_USERNAME" in os.environ else "netrc")
    end = pd.Timestamp.now(tz="America/Los_Angeles").strftime("%Y-%m-%d")
    granules = []
    for short_name in ncfg["short_names"]:
        found = earthaccess.search_data(
            short_name=short_name, bounding_box=tuple(ncfg["bbox"]), temporal=(ncfg["start_date"], end)
        )
        log(f"{short_name}: {len(found):,} granules {ncfg['start_date']} to {end}")
        granules.extend(found)
    gt = granule_table(granules)
    gt = gt[gt["direction"].isin(ncfg["pass_directions"])].drop_duplicates("granule").reset_index(drop=True)

    tasks = []
    for g in gt.itertuples():
        hit = shapely.contains(g.polygon, site_points)
        if hit.any():
            tasks.append((g.Index, sites[hit]))
    log(f"{len(gt):,} {ncfg['pass_directions']} granules, {len(tasks):,} cover at least one cell, "
        f"{sum(len(c) for _, c in tasks):,} granule-cell pairs")

    fs = earthaccess.get_fsspec_https_session()
    rows = []
    with ThreadPoolExecutor(max_workers=ncfg["num_threads"]) as pool:
        futures = {
            pool.submit(read_granule, fs, gt.at[gi, "url"], ncfg["frequency"], cells, grid_crs,
                        ncfg["min_valid_fraction"]): gi
            for gi, cells in tasks
        }
        for k, fut in enumerate(as_completed(futures), 1):
            gi = futures[fut]
            try:
                got = fut.result()
            except Exception as exc:
                log(f"WARNING: {gt.at[gi, 'granule']} failed: {exc}")
                continue
            for r in got:
                r.update(granule=gt.at[gi, "granule"], direction=gt.at[gi, "direction"], start=gt.at[gi, "start"])
            rows.extend(got)
            if k % 25 == 0 or k == len(futures):
                log(f"{k}/{len(futures)} granules read, {len(rows):,} cell observations")

    obs = pd.DataFrame(rows)
    if obs.empty:
        raise RuntimeError("No NISAR observations at sample cells")
    obs["date"] = obs["start"].dt.tz_convert("America/Los_Angeles").dt.tz_localize(None).dt.normalize()
    obs.to_parquet(os.path.join(cache_dir, "nisar_obs.parquet"), index=False)

    daily = obs.groupby(["site", "date"])[["hh", "hv"]].mean()
    times = pd.date_range(daily.index.get_level_values("date").min(), end, freq="D")
    ds = xr.Dataset(
        {
            name: (("site", "time"), np.full((len(sites), len(times)), np.nan, dtype=np.float32))
            for name in POLS
        },
        coords={"site": sites.index.to_numpy(), "time": times},
    )
    si = daily.index.get_level_values("site").to_numpy()
    ti = times.get_indexer(daily.index.get_level_values("date"))
    for name in POLS:
        ds[name].values[si, ti] = 10.0 * np.log10(daily[name].to_numpy())
        ds[name].attrs.update(units="dB", long_name=f"NISAR GCOV {name.upper()} gamma0, mean over 375 m cell")
    ds.attrs["time_convention"] = "Pacific (America/Los_Angeles) calendar day of acquisition"
    out_path = os.path.join(cache_dir, "nisar.nc")
    ds.to_netcdf(out_path + ".partial")
    os.replace(out_path + ".partial", out_path)
    log(f"wrote {out_path}: {len(obs):,} observations at {obs['site'].nunique():,} cells on "
        f"{daily.index.get_level_values('date').nunique():,} dates")


if __name__ == "__main__":
    main()

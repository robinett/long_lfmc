#!/usr/bin/env python3
"""Pull the NISAR GCOV HH/HV the model needs: acquisitions coincident with NFMD forest samples.

An acquisition at a 375 m sample cell is pulled only if an NFMD sample at that cell falls on its Pacific
date or within the following seq_window_days - 1 days, i.e. it lands inside some sample's input window.
For each such granule-cell pair only the pixels inside the cell outline are streamed from Earthdata
(HTTP range requests through earthaccess) and averaged in linear gamma0.

Run where Earthdata credentials are available (~/.netrc, or EARTHDATA_USERNAME/EARTHDATA_PASSWORD).
Resumable: granules already listed in the granule log are skipped, so re-running picks up newly
published granules and retries failures. Writes, under paths.nisar_dir:
  nisar_gcov_cells.parquet    one row per granule-cell observation (iy, ix, Pacific date, linear hh/hv,
                              valid fractions, pixel count, granule, direction, start time)
  nisar_gcov_granules.csv     one row per processed granule (cells requested, observations, status)
"""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import earthaccess
import h5py
import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer

from build_sample_index import load_forest_samples
from common import DEFAULT_CONFIG, load_config, load_grid, log

HALF_CELL = 187.5
POLS = {"hh": "HHHH", "hv": "HVHV"}
OBS_FILE = "nisar_gcov_cells.parquet"
GRANULE_FILE = "nisar_gcov_granules.csv"
CHECKPOINT_EVERY = 25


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
    out = pd.DataFrame(rows).drop_duplicates("granule").reset_index(drop=True)
    out["date"] = out["start"].dt.tz_convert("America/Los_Angeles").dt.tz_localize(None).dt.normalize()
    return out


def read_granule(fs, url, freq, cells, grid_crs):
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
        expected = (2 * HALF_CELL) ** 2 / abs(dx * dy)
        for cell in cells.itertuples():
            corners_x = cell.x + np.array([-HALF_CELL, HALF_CELL, HALF_CELL, -HALF_CELL])
            corners_y = cell.y + np.array([-HALF_CELL, -HALF_CELL, HALF_CELL, HALF_CELL])
            ux, uy = to_utm.transform(corners_x, corners_y)
            c0 = max(int(np.ceil((ux.min() - xc[0]) / dx)), 0)
            c1 = min(int(np.floor((ux.max() - xc[0]) / dx)) + 1, xc.size)
            r0 = max(int(np.ceil((uy.max() - yc[0]) / dy)), 0)
            r1 = min(int(np.floor((uy.min() - yc[0]) / dy)) + 1, yc.size)
            if c1 <= c0 or r1 <= r0:
                continue
            # the Albers cell is rotated in UTM, so keep only pixel centres inside its outline
            px, py = np.meshgrid(xc[c0:c1], yc[r0:r1])
            inside = shapely.contains_xy(shapely.Polygon(zip(ux, uy)), px, py)
            row = {"iy": cell.iy, "ix": cell.ix, "n_pixels": int(inside.sum())}
            for name, term in POLS.items():
                block = g[term][r0:r1, c0:c1]
                valid = inside & np.isfinite(block) & (block > 0)
                row[f"{name}_valid"] = float(valid.sum() / expected)
                row[name] = float(block[valid].mean()) if valid.any() else np.nan
            if np.isfinite(row["hh"]) or np.isfinite(row["hv"]):
                out.append(row)
    return out


def coincident_pairs(gt, cells, samples, window_days):
    """Granule-cell pairs whose Pacific date falls inside some NFMD sample's input window at that cell."""
    points = shapely.points(cells["longitude"], cells["latitude"])
    sample_dates = {k: np.sort(v.unique().to_numpy()) for k, v in samples.groupby(["iy", "ix"])["date"]}
    window = np.timedelta64(window_days - 1, "D")
    tasks = []
    for g in gt.itertuples():
        hit = cells[shapely.contains(g.polygon, points)]
        if hit.empty:
            continue
        gdate = np.datetime64(g.date)
        keep = []
        for c in hit.itertuples():
            d = sample_dates[(c.iy, c.ix)]
            i = np.searchsorted(d, gdate)
            keep.append(i < d.size and d[i] <= gdate + window)
        hit = hit[np.array(keep)]
        if not hit.empty:
            tasks.append((g.Index, hit))
    return tasks


def save(nisar_dir, obs, granules):
    for name, df, writer in [(OBS_FILE, obs, "to_parquet"), (GRANULE_FILE, granules, "to_csv")]:
        path = os.path.join(nisar_dir, name)
        getattr(df, writer)(path + ".partial", index=False)
        os.replace(path + ".partial", path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    args = parser.parse_args()
    cfg = load_config(args.config)
    ncfg = cfg["nisar"]
    nisar_dir = cfg["paths"]["nisar_dir"]
    os.makedirs(nisar_dir, exist_ok=True)
    window_days = cfg["features"]["seq_window_days"]

    samples = load_forest_samples(cfg)
    samples = samples[samples["date"] >= pd.Timestamp(ncfg["start_date"])]
    cells = samples[["iy", "ix", "latitude", "longitude"]].drop_duplicates(["iy", "ix"]).reset_index(drop=True)
    grid_x, grid_y, grid_crs = load_grid(cfg)
    cells["x"], cells["y"] = grid_x[cells["ix"]], grid_y[cells["iy"]]
    end = samples["date"].max()
    log(f"{len(samples):,} NFMD forest samples at {len(cells):,} cells from {ncfg['start_date']} to {end:%Y-%m-%d}")

    earthaccess.login(strategy="environment" if "EARTHDATA_USERNAME" in os.environ else "netrc")
    granules = []
    for short_name in ncfg["short_names"]:
        found = earthaccess.search_data(
            short_name=short_name, bounding_box=tuple(ncfg["bbox"]), temporal=(ncfg["start_date"], f"{end:%Y-%m-%d}")
        )
        log(f"{short_name}: {len(found):,} granules {ncfg['start_date']} to {end:%Y-%m-%d}")
        granules.extend(found)
    gt = granule_table(granules)
    gt = gt[gt["direction"].isin(ncfg["pass_directions"])].reset_index(drop=True)
    tasks = coincident_pairs(gt, cells, samples, window_days)
    log(f"{len(gt):,} {ncfg['pass_directions']} granules; {len(tasks):,} have acquisitions inside an NFMD "
        f"sample's {window_days}-day window, {sum(len(c) for _, c in tasks):,} granule-cell pairs")

    obs_path = os.path.join(nisar_dir, OBS_FILE)
    gran_path = os.path.join(nisar_dir, GRANULE_FILE)
    obs = pd.read_parquet(obs_path) if os.path.exists(obs_path) else pd.DataFrame()
    done = pd.read_csv(gran_path) if os.path.exists(gran_path) else pd.DataFrame(columns=["granule", "status"])
    finished = set(done.loc[done["status"] == "ok", "granule"])
    done = done[done["status"] == "ok"]
    # cells added since the last run need their granules again
    requested = done.set_index("granule")["cells"].to_dict() if "cells" in done else {}
    tasks = [(gi, c) for gi, c in tasks
             if gt.at[gi, "granule"] not in finished or requested.get(gt.at[gi, "granule"]) != len(c)]
    if not obs.empty:
        obs = obs[~obs["granule"].isin({gt.at[gi, "granule"] for gi, _ in tasks})]
    log(f"{len(finished):,} granules already pulled; {len(tasks):,} to read with {ncfg['num_threads']} threads")

    fs = earthaccess.get_fsspec_https_session()
    new_obs, new_gran = [], []
    with ThreadPoolExecutor(max_workers=ncfg["num_threads"]) as pool:
        futures = {pool.submit(read_granule, fs, gt.at[gi, "url"], ncfg["frequency"], c, grid_crs): (gi, c)
                   for gi, c in tasks}
        for k, fut in enumerate(as_completed(futures), 1):
            gi, c = futures[fut]
            meta = gt.loc[gi, ["granule", "direction", "start", "date"]].to_dict()
            try:
                rows = fut.result()
                status = "ok"
            except Exception as exc:
                log(f"WARNING: {meta['granule']} failed: {exc}")
                rows, status = [], f"failed: {type(exc).__name__}"
            new_obs.extend({**r, **meta} for r in rows)
            new_gran.append({**meta, "cells": len(c), "observations": len(rows), "status": status})
            if k % CHECKPOINT_EVERY == 0 or k == len(futures):
                obs_all = pd.concat([obs, pd.DataFrame(new_obs)], ignore_index=True)
                gran_all = pd.concat([done, pd.DataFrame(new_gran)], ignore_index=True)
                save(nisar_dir, obs_all, gran_all)
                n_fail = sum(g["status"] != "ok" for g in new_gran)
                log(f"{k}/{len(futures)} granules read, {len(new_obs):,} new cell observations, {n_fail} failed")

    if tasks:
        obs = pd.concat([obs, pd.DataFrame(new_obs)], ignore_index=True)
    log(f"{len(obs):,} observations at {obs[['iy', 'ix']].drop_duplicates().shape[0] if len(obs) else 0:,} cells "
        f"in {os.path.join(nisar_dir, OBS_FILE)}")


if __name__ == "__main__":
    main()

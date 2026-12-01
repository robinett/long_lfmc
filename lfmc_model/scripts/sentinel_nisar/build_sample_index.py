#!/usr/bin/env python3
"""Forest LFMC sample index from NFMD, snapped to the 375 m grid.

One row per (375 m cell, Pacific date, species), LFMC averaged over repeat samples.
Writes <work_dir>/sample_index.parquet.
"""

import argparse
import os

import numpy as np
import pandas as pd

from common import DEFAULT_CONFIG, load_config, load_grid, log, snap_to_grid

DATE_COL = "Date-Time (ex. 2024-01-26T00:00:00+00:00)"
STRATIFIER_CODES = {"deciduous_forest": 41, "evergreen_forest": 42, "mixed_forest": 43}


def load_forest_samples(cfg):
    """NFMD forest LFMC rows with Pacific sample date, snapped to the 375 m grid (one row per NFMD sample)."""
    paths, scfg = cfg["paths"], cfg["samples"]
    df = pd.read_csv(paths["nfmd_samples"], dtype=str)
    log(f"NFMD rows: {len(df):,}")
    df = df[df["Category"] != "Dead"].copy()
    log(f"live-fuel rows: {len(df):,}")

    mapping = pd.read_csv(paths["species_mapping"]).set_index("species")["landcover"]
    df["landcover"] = df["Fuel Type"].map(mapping)
    unmapped = df.loc[df["landcover"].isna(), "Fuel Type"].value_counts()
    if len(unmapped):
        log(f"dropping {unmapped.sum():,} rows of {len(unmapped)} species missing from the mapping: "
            f"{unmapped.to_dict()}")
    df = df[df["landcover"].isin(scfg["forest_classes"])].copy()
    log(f"forest rows: {len(df):,} ({df['landcover'].value_counts().to_dict()})")

    # NFMD timestamps are mostly local-midnight placeholders stored at 04-08Z. Shifting by +3 h before
    # taking the Pacific calendar date maps those to their intended day and keeps daytime samples on
    # their Pacific day.
    ts = pd.to_datetime(df[DATE_COL], utc=True)
    df["date"] = (ts + pd.Timedelta(hours=3)).dt.tz_convert("America/Los_Angeles").dt.tz_localize(None).dt.normalize()
    df["lfmc"] = pd.to_numeric(df["Sample Avg Value"], errors="coerce")
    lo, hi = scfg["lfmc_range"]
    df = df[
        df["lfmc"].between(lo, hi)
        & (df["date"] >= pd.Timestamp(scfg["start_date"]))
        & (df["date"] <= pd.Timestamp(scfg["end_date"]))
    ].copy()
    log(f"rows in LFMC range {lo}-{hi} and {scfg['start_date']} to {scfg['end_date']}: {len(df):,}")

    sites = pd.read_csv(paths["nfmd_sites"], dtype={"Site ID": str})[["Site ID", "Latitude", "Longitude"]]
    sites = sites.drop_duplicates("Site ID").rename(columns={"Site ID": "SiteId"})
    df = df.merge(sites, on="SiteId", how="inner")
    grid_x, grid_y, crs_wkt = load_grid(cfg)
    iy, ix, clon, clat = snap_to_grid(df["Longitude"], df["Latitude"], grid_x, grid_y, crs_wkt)
    df["iy"], df["ix"], df["longitude"], df["latitude"] = iy, ix, clon, clat
    n_out = int((iy < 0).sum())
    df = df[df["iy"] >= 0]
    log(f"rows with a site inside the 375 m grid: {len(df):,} ({n_out:,} outside)")
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    args = parser.parse_args()
    cfg = load_config(args.config)
    paths = cfg["paths"]
    df = load_forest_samples(cfg)

    out = (
        df.groupby(["iy", "ix", "date", "Fuel Type"], as_index=False)
        .agg(
            target_value=("lfmc", "mean"),
            n_samples=("lfmc", "size"),
            latitude=("latitude", "first"),
            longitude=("longitude", "first"),
            landcover=("landcover", "first"),
            site_ids=("SiteId", lambda s: ";".join(sorted(set(s)))),
        )
        .rename(columns={"Fuel Type": "species"})
        .sort_values(["date", "iy", "ix"])
        .reset_index(drop=True)
    )
    out["stratifier"] = out["landcover"].map(STRATIFIER_CODES).astype(np.int64)
    out["target_name"] = "lfmc"

    os.makedirs(paths["work_dir"], exist_ok=True)
    out_path = os.path.join(paths["work_dir"], "sample_index.parquet")
    out.to_parquet(out_path, index=False)
    log(f"wrote {len(out):,} samples at {out[['iy', 'ix']].drop_duplicates().shape[0]:,} cells, "
        f"{out['date'].min():%Y-%m-%d} to {out['date'].max():%Y-%m-%d}, per year "
        f"{out['date'].dt.year.value_counts().sort_index().to_dict()} -> {out_path}")


if __name__ == "__main__":
    main()

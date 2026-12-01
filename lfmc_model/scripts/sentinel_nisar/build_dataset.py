#!/usr/bin/env python3
"""Assemble model tensors for one SAR domain from the sample index and the site cache.

Output matches what train_multitarget_longweather_vvvh.py loads (X_short, X_long, X_static, Y, source,
stratifier, info.csv, var_names.json), written to <work_dir>/inputs/<domain>/.

  X_long   (N, weather_lookback_days, 9)  PRISM vars + lfrac, oldest day first, ending on the sample date
  X_short  (N, seq_window_days, 5)        sar_co, sar_cross, lai, sar_obs, lfrac, ending on the sample date
  X_static (N, 1, 16)                     terrain, soils, canopy height, NLCD fractions for the sample year

sar_co/sar_cross are VV/VH for sentinel and HH/HV for nisar; lai is GLASS for sentinel and MODIS for
nisar (GLASS ends 2025-12-27). Days without an acquisition carry the
last observation forward (sar_obs marks real acquisitions); LAI is linearly interpolated from the
8-day composites. Samples with no acquisition in the window, or any missing weather, LAI or static
value, are dropped.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import xarray as xr

from common import DEFAULT_CONFIG, load_config, log

# domain -> (SAR cache file, SAR variables, LAI cache file)
DOMAINS = {"sentinel": ("sar", ["vv", "vh"], "lai"), "nisar": ("nisar", ["hh", "hv"], "modis_lai")}
# GLASS composites are labelled by their first day; treat each as representing its mid-point
LAI_CENTER_OFFSET = pd.Timedelta(days=4)


def daily_calendar(ds):
    times = pd.DatetimeIndex(ds["time"].values).normalize()
    full = pd.date_range(times.min(), times.max(), freq="D")
    return ds.assign_coords(time=times).reindex(time=full)


def gather(arr, calendar, site, dates, length):
    """arr[site, t-length+1 .. t] for each sample, oldest first; NaN where outside the calendar."""
    t = calendar.get_indexer(dates)
    idx = np.where(t[:, None] >= 0, t[:, None] + np.arange(-length + 1, 1)[None, :], -1)
    valid = (idx >= 0) & (idx < arr.shape[1])
    out = np.full(idx.shape, np.nan, dtype=np.float32)
    out[valid] = arr[np.broadcast_to(site[:, None], idx.shape)[valid], idx[valid]]
    return out


def forward_fill(arr):
    """Carry the last finite value forward along axis 1."""
    idx = np.where(np.isfinite(arr), np.arange(arr.shape[1])[None, :], 0)
    np.maximum.accumulate(idx, axis=1, out=idx)
    out = arr[np.arange(arr.shape[0])[:, None], idx]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=list(DOMAINS))
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    args = parser.parse_args()
    cfg = load_config(args.config)
    work_dir = cfg["paths"]["work_dir"]
    fcfg = cfg["features"]
    cache_dir = os.path.join(work_dir, "site_cache")
    out_dir = os.path.join(work_dir, "inputs", args.domain)
    n_long, n_short = fcfg["weather_lookback_days"], fcfg["seq_window_days"]

    index = pd.read_parquet(os.path.join(work_dir, "sample_index.parquet"))
    sites = pd.read_parquet(os.path.join(cache_dir, "sites.parquet"))
    index = index.merge(sites[["site", "iy", "ix"]], on=["iy", "ix"], how="left")
    sar_file, sar_vars, lai_file = DOMAINS[args.domain]
    sar = daily_calendar(xr.open_dataset(os.path.join(cache_dir, f"{sar_file}.nc")).load())
    sar_cal = pd.DatetimeIndex(sar["time"].values)
    # only samples whose whole SAR window falls inside this domain's record
    first_ok = sar_cal[0] + pd.Timedelta(days=n_short - 1)
    index = index[(index["date"] >= first_ok) & (index["date"] <= sar_cal[-1])].reset_index(drop=True)
    log(f"{args.domain}: {len(index):,} samples with dates {first_ok:%Y-%m-%d} to {sar_cal[-1]:%Y-%m-%d}")
    if index.empty:
        raise RuntimeError("No samples inside the SAR record")
    site = index["site"].to_numpy()
    dates = pd.DatetimeIndex(index["date"])
    keep = np.ones(len(index), dtype=bool)

    # weather
    prism = daily_calendar(xr.open_dataset(os.path.join(cache_dir, "prism.nc")).load())
    prism_cal = pd.DatetimeIndex(prism["time"].values)
    x_long = np.stack(
        [gather(prism[v].values, prism_cal, site, dates, n_long) for v in fcfg["prism_vars"]], axis=-1
    )
    ok = np.isfinite(x_long).all(axis=(1, 2))
    log(f"complete {n_long}-day PRISM record ({prism_cal[0]:%Y-%m-%d} to {prism_cal[-1]:%Y-%m-%d}): "
        f"{ok.sum():,}/{len(ok):,}")
    keep &= ok

    # SAR: real acquisitions in the window, last observation carried forward, back-filled at the start
    sar_cols = []
    obs = None
    for v in sar_vars:
        raw = gather(sar[v].values, sar_cal, site, dates, n_short)
        obs = np.isfinite(raw) if obs is None else obs & np.isfinite(raw)
        carried = gather(forward_fill(sar[v].values), sar_cal, site, dates, n_short)
        backfill = forward_fill(carried[:, ::-1])[:, ::-1]
        sar_cols.append(np.where(np.isfinite(carried), carried, backfill))
    ok = obs.any(axis=1)
    log(f"at least one {args.domain} acquisition in the {n_short}-day window: {ok.sum():,}/{len(ok):,}; "
        f"median acquisitions per window {np.median(obs[ok].sum(axis=1)) if ok.any() else 0:.0f}")
    keep &= ok

    # LAI, interpolated to each day in the window
    lai = xr.open_dataset(os.path.join(cache_dir, f"{lai_file}.nc")).load()
    lai_t = (pd.DatetimeIndex(lai["time"].values) + LAI_CENTER_OFFSET).values.astype("datetime64[D]").astype(np.int64)
    win_days = (dates.values.astype("datetime64[D]").astype(np.int64)[:, None]
                + np.arange(-n_short + 1, 1)[None, :])
    lai_vals = lai["LAI"].values
    x_lai = np.full((len(index), n_short), np.nan, dtype=np.float32)
    for s in np.unique(site):
        rows = np.flatnonzero(site == s)
        series = lai_vals[s]
        good = np.isfinite(series)
        if good.sum() < 2:
            continue
        x_lai[rows] = np.interp(win_days[rows], lai_t[good], series[good], left=np.nan, right=np.nan)
    ok = np.isfinite(x_lai).all(axis=1)
    log(f"complete {lai_file} window: {ok.sum():,}/{len(ok):,}")
    keep &= ok

    # static
    static = xr.open_dataset(os.path.join(cache_dir, "static.nc")).load()
    static_names = [v for vs in fcfg["static_vars"].values() for v in vs]
    years = static["year"].values if "year" in static.coords else None
    cols = []
    for v in static_names:
        da = static[v]
        if "year" in da.dims:
            yr = np.clip(dates.year.to_numpy(), years.min(), years.max())
            cols.append(da.values[site, np.searchsorted(years, yr)])
        else:
            cols.append(da.values[site])
    x_static = np.stack(cols, axis=-1).astype(np.float32)[:, None, :]
    ok = np.isfinite(x_static).all(axis=(1, 2))
    log(f"complete static features: {ok.sum():,}/{len(ok):,}")
    keep &= ok

    lfrac_long = np.linspace(1.0, 0.0, n_long, dtype=np.float32)
    lfrac_short = np.linspace(1.0, 0.0, n_short, dtype=np.float32)
    x_long = np.concatenate([x_long, np.broadcast_to(lfrac_long[None, :, None], (len(index), n_long, 1))], axis=-1)
    x_short = np.stack(sar_cols + [x_lai, obs.astype(np.float32),
                                   np.broadcast_to(lfrac_short[None, :], (len(index), n_short))], axis=-1)

    index = index[keep].reset_index(drop=True)
    log(f"kept {keep.sum():,}/{len(keep):,} samples at {index['site'].nunique():,} cells; per year "
        f"{index['date'].dt.year.value_counts().sort_index().to_dict()}")
    if index.empty:
        raise RuntimeError("No samples left after filtering")

    os.makedirs(out_dir, exist_ok=True)
    torch.save(torch.from_numpy(np.ascontiguousarray(x_short[keep], dtype=np.float32)), os.path.join(out_dir, "X_short.pt"))
    torch.save(torch.from_numpy(np.ascontiguousarray(x_long[keep], dtype=np.float32)), os.path.join(out_dir, "X_long.pt"))
    torch.save(torch.from_numpy(np.ascontiguousarray(x_static[keep])), os.path.join(out_dir, "X_static.pt"))
    torch.save(torch.from_numpy(index["target_value"].to_numpy(np.float32)[:, None, None]), os.path.join(out_dir, "Y.pt"))
    torch.save(torch.zeros(len(index), dtype=torch.int64), os.path.join(out_dir, "source.pt"))
    np.save(os.path.join(out_dir, "stratifier.npy"), index["stratifier"].to_numpy(np.float64))
    info = index.assign(source="nfmd", source_legible="nfmd")
    info.to_csv(os.path.join(out_dir, "info.csv"), index=False)
    var_names = {
        "short_vars": ["sar_co", "sar_cross", "lai", "sar_obs", "lfrac"],
        "long_vars": list(fcfg["prism_vars"]) + ["lfrac"],
        "static_vars": static_names,
        "info_vars": ["date", "latitude", "longitude", "source", "source_legible"],
        "lfmc_vars": ["lfmc"],
    }
    with open(os.path.join(out_dir, "var_names.json"), "w") as f:
        json.dump(var_names, f)
    with open(os.path.join(out_dir, "build_config.json"), "w") as f:
        json.dump({"domain": args.domain, "sar_vars": sar_vars, "lai": lai_file, "features": fcfg}, f, indent=2)
    log(f"wrote {out_dir}: X_short {x_short[keep].shape}, X_long {x_long[keep].shape}, X_static {x_static[keep].shape}")


if __name__ == "__main__":
    main()

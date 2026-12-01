"""Shared helpers for the Sentinel-1 -> NISAR forest LFMC scripts."""

import glob
import os
import re
import time

import netCDF4
import numpy as np
import yaml
from pyproj import Transformer

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.join(HERE, "config.yaml")
T0 = time.time()


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')} +{time.time() - T0:7.0f}s] {msg}", flush=True)


def load_config(path=DEFAULT_CONFIG):
    """Load a config; a `base:` key names another config whose sections this one overrides key by key."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    base_name = cfg.pop("base", None)
    if base_name is None:
        return cfg
    base = load_config(os.path.join(os.path.dirname(os.path.abspath(path)), base_name))
    for section, values in cfg.items():
        base.setdefault(section, {}).update(values)
    return base


def yearly_files(pattern):
    """{year: path} for files whose name ends in _<year>.nc."""
    out = {}
    for path in sorted(glob.glob(pattern)):
        m = re.search(r"_(\d{4})\.nc$", path)
        if m:
            out[int(m.group(1))] = path
    if not out:
        raise FileNotFoundError(f"No yearly files match {pattern}")
    return out


def load_grid(cfg):
    """x, y and CRS WKT of the 375 m grid, read from the first annual SAR file."""
    path = next(iter(yearly_files(cfg["paths"]["sar_glob"]).values()))
    with netCDF4.Dataset(path) as nc:
        return nc["x"][:].data, nc["y"][:].data, nc["spatial_ref"].getncattr("crs_wkt")


def snap_to_grid(lon, lat, grid_x, grid_y, crs_wkt):
    """Row/column of the 375 m cell containing each point (-1 outside) and the cell-centre lon/lat."""
    to_grid = Transformer.from_crs("EPSG:4326", crs_wkt, always_xy=True)
    to_ll = Transformer.from_crs(crs_wkt, "EPSG:4326", always_xy=True)
    x, y = to_grid.transform(np.asarray(lon, float), np.asarray(lat, float))
    ix = np.rint((x - grid_x[0]) / (grid_x[1] - grid_x[0])).astype(np.int64)
    iy = np.rint((y - grid_y[0]) / (grid_y[1] - grid_y[0])).astype(np.int64)
    outside = (ix < 0) | (ix >= grid_x.size) | (iy < 0) | (iy >= grid_y.size)
    ix[outside] = -1
    iy[outside] = -1
    cx = np.where(outside, np.nan, grid_x[np.clip(ix, 0, None)])
    cy = np.where(outside, np.nan, grid_y[np.clip(iy, 0, None)])
    clon, clat = to_ll.transform(cx, cy)
    return iy, ix, clon, clat

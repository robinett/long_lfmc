import argparse
import os
import time

import numpy as np
from pyproj import Transformer

import create_grid

# Same anchor points as main.py. Sharing the NW anchor makes cell edges coincide
# with the 500 m grid every 1500 m (4 x 375 = 3 x 500).
X_WEST = [-124.826015, 40.430961]
X_EAST = [-93.508292, 29.764377]
Y_SOUTH = [-97.396381, 25.837163]
Y_NORTH = [-123.369077, 49.199870]
PROJ = "EPSG:5070"
RES = 375


def main():
    p = argparse.ArgumentParser(
        description="Create the 375 m EPSG:5070 western US grid"
    )
    p.add_argument(
        '--shapefile',
        type=str,
        required=True,
        help='Path to cb_2024_us_state_5m.shp'
    )
    p.add_argument(
        '--out_path',
        type=str,
        required=True,
        help='Output path for epsg5070_375m_westUS_grid.nc4'
    )
    args = p.parse_args()

    t0 = time.time()
    print(f'creating {RES} m grid', flush=True)
    grid = create_grid.create_grid(
        [X_WEST, Y_SOUTH, X_EAST, Y_NORTH], RES, PROJ, args.shapefile
    )
    # create_grid drops all-NaN rows, including the empty rows between Point
    # Roberts, WA and the mainland. rioxarray derives resolution from the first
    # and last coordinates, so that gap would shift reproject_match output by
    # up to ~2.6 km. Restore those rows as NaN to keep spacing uniform.
    x = grid['x'].values
    y = np.arange(grid['y'].values[0], grid['y'].values[-1] - RES / 2, -RES)
    print(f"filling y gaps: {grid.sizes['y']} rows to {y.size}", flush=True)
    grid = grid.drop_vars(['lon', 'lat']).reindex(y=y, method='nearest', tolerance=RES / 4)
    lon, lat = Transformer.from_crs(PROJ, "EPSG:4326", always_xy=True).transform(
        *np.meshgrid(x, y)
    )
    grid = grid.assign_coords(lon=(("y", "x"), lon), lat=(("y", "x"), lat))
    n_valid = int(grid['random_vals'].notnull().sum())
    print(
        f"grid dims y={grid.sizes['y']} x={grid.sizes['x']}, "
        f"valid cells={n_valid}, elapsed={time.time() - t0:.0f}s",
        flush=True
    )

    print(f'saving grid to {args.out_path}', flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_path)), exist_ok=True)
    grid.to_netcdf(
        args.out_path,
        format='NETCDF4',
        engine='netcdf4',
        encoding={
            var: {"zlib": True, "complevel": 4}
            for var in grid.data_vars
        }
    )
    print(f'done, elapsed={time.time() - t0:.0f}s', flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Merge NFMD LFMC exports into one raw-format CSV (same columns as the NFMD download).

Rows are de-duplicated on Sample Id; when a sample appears in more than one export the row from the
later file on the command line wins.
"""

import argparse
import os
import time

import pandas as pd

DATE_COL = "Date-Time (ex. 2024-01-26T00:00:00+00:00)"
T0 = time.time()


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')} +{time.time() - T0:5.0f}s] {msg}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", help="NFMD export CSVs, oldest first")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    frames = []
    for i, path in enumerate(args.inputs):
        df = pd.read_csv(path, dtype=str)
        dates = pd.to_datetime(df[DATE_COL], utc=True)
        log(f"{path}: {len(df):,} rows, {dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d}, "
            f"categories {df['Category'].value_counts().to_dict()}")
        frames.append(df.assign(_order=i))

    columns = list(frames[0].columns.drop("_order"))
    combined = (
        pd.concat(frames, ignore_index=True)
        .sort_values("_order")
        .drop_duplicates("Sample Id", keep="last")
        .drop(columns="_order")
    )
    combined = combined.assign(_date=pd.to_datetime(combined[DATE_COL], utc=True)).sort_values(["_date", "SiteId"])
    log(f"combined: {len(combined):,} unique samples, {combined['_date'].min():%Y-%m-%d} to "
        f"{combined['_date'].max():%Y-%m-%d}, categories {combined['Category'].value_counts().to_dict()}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    combined[columns].to_csv(args.out, index=False)
    log(f"wrote {args.out}")


if __name__ == "__main__":
    main()

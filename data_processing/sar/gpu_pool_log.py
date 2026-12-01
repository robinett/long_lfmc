"""Sample the amdgpu TTM pool, GPU clients, and top memory users to a CSV."""
import argparse
import csv
import glob
import os
import re
import time
from datetime import datetime
from pathlib import Path

INTERVAL_S = 5
PROGRESS_EVERY = 60
TOP_N = 5
CLK_TCK = os.sysconf("SC_CLK_TCK")
PAGE_BYTES = os.sysconf("SC_PAGE_SIZE")
GB = 2**30
GTT_UNITS = {"B": 1, "KiB": 2**10, "MiB": 2**20, "GiB": 2**30}
MEMINFO_FIELDS = ["GPUActive", "GPUReclaim", "MemAvailable", "Shmem", "Cached"]
COLUMNS = [
    "time",
    "gpu_active_gb",
    "gpu_reclaim_gb",
    "mem_available_gb",
    "shmem_gb",
    "cached_gb",
    "client_gtt_total_gb",
    "top_gtt",
    "top_rss",
    "localsearch_cpu_pct",
    "localsearch_procs",
    "new_procs",
]


def read_meminfo():
    values = {}
    with open("/proc/meminfo") as f:
        for line in f:
            name, rest = line.split(":", 1)
            if name in MEMINFO_FIELDS:
                values[name] = int(rest.split()[0]) * 1024 / GB
    return values


def read_processes():
    """Return {pid: (comm, rss_bytes, cpu_ticks, state)}, skipping processes that exit mid-read."""
    procs = {}
    for path in glob.glob("/proc/[0-9]*/stat"):
        pid = path.split("/")[2]
        try:
            with open(path) as f:
                stat = f.read()
            with open(f"/proc/{pid}/statm") as f:
                rss_pages = int(f.read().split()[1])
        except (OSError, IndexError, ValueError):
            continue
        # comm can contain spaces and parens, so split around the outermost parens.
        comm = stat[stat.index("(") + 1 : stat.rindex(")")]
        fields = stat[stat.rindex(")") + 2 :].split()
        procs[pid] = (comm, rss_pages * PAGE_BYTES, int(fields[11]) + int(fields[12]), fields[0])
    return procs


def read_client_gtt():
    """Return {pid: gtt_bytes}, counting each pid + drm-client-id once."""
    clients = {}
    for path in glob.glob("/proc/[0-9]*/fdinfo/*"):
        try:
            with open(path) as f:
                text = f.read()
        except OSError:
            continue
        if "drm-driver" not in text:
            continue
        gtt = re.search(r"drm-total-gtt:\s*(\d+)\s*(\w+)", text)
        if gtt is None:
            continue
        client = re.search(r"drm-client-id:\s*(\d+)", text)
        key = (path.split("/")[2], client[1] if client else path)
        clients[key] = int(gtt[1]) * GTT_UNITS.get(gtt[2], 1)
    totals = {}
    for (pid, _), value in clients.items():
        totals[pid] = totals.get(pid, 0) + value
    return totals


def format_top(values, procs):
    top = sorted(values.items(), key=lambda item: -item[1])[:TOP_N]
    return ";".join(
        f"{procs[pid][0] if pid in procs else '?'}:{pid}:{value / GB:.3f}" for pid, value in top
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out_dir", required=True, type=Path)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"gpu_pool_{datetime.now():%Y%m%d}.csv"
    is_new = not out_path.exists()
    print(f"{datetime.now():%F %T} logging every {INTERVAL_S} s to {out_path}", flush=True)

    prev_procs = {}
    prev_time = None
    samples = 0
    peak_pool = 0.0
    with open(out_path, "a", newline="") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(COLUMNS)
        while True:
            start = time.monotonic()
            mem = read_meminfo()
            procs = read_processes()
            gtt = read_client_gtt()

            localsearch = {pid: p for pid, p in procs.items() if p[0].startswith("localsearch")}
            cpu_pct = ""
            if prev_time is not None:
                ticks = sum(
                    p[2] - prev_procs[pid][2] if pid in prev_procs else 0
                    for pid, p in localsearch.items()
                )
                cpu_pct = f"{100 * ticks / CLK_TCK / (start - prev_time):.1f}"
            new_comms = sorted({p[0] for pid, p in procs.items() if pid not in prev_procs}) if prev_procs else []

            writer.writerow([
                datetime.now().astimezone().isoformat(timespec="seconds"),
                f"{mem.get('GPUActive', 0):.3f}",
                f"{mem.get('GPUReclaim', 0):.3f}",
                f"{mem['MemAvailable']:.3f}",
                f"{mem['Shmem']:.3f}",
                f"{mem['Cached']:.3f}",
                f"{sum(gtt.values()) / GB:.3f}",
                format_top(gtt, procs),
                format_top({pid: p[1] for pid, p in procs.items()}, procs),
                cpu_pct,
                ";".join(f"{p[0]}:{pid}:{p[3]}" for pid, p in localsearch.items()),
                ";".join(new_comms),
            ])
            f.flush()
            os.fsync(f.fileno())

            samples += 1
            pool = mem.get("GPUActive", 0) + mem.get("GPUReclaim", 0)
            peak_pool = max(peak_pool, pool)
            if samples % PROGRESS_EVERY == 1:
                print(
                    f"{datetime.now():%F %T} samples={samples} pool={pool:.2f} GB "
                    f"peak={peak_pool:.2f} GB available={mem['MemAvailable']:.1f} GB "
                    f"localsearch_cpu={cpu_pct or 'n/a'}%",
                    flush=True,
                )

            prev_procs = procs
            prev_time = start
            time.sleep(max(0, INTERVAL_S - (time.monotonic() - start)))


if __name__ == "__main__":
    main()

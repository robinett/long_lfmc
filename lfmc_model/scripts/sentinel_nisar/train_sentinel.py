#!/usr/bin/env python3
"""Generate site folds for the Sentinel dataset and train the single-task fusion model on it.

Runs generate_longweather_fold_info.py, then train_multitarget_longweather_vvvh.py with the settings in
the config's train section. Outputs go to <work_dir>/runs/; the run directory to pass to
finetune_nisar.py is printed at the end.
"""

import argparse
import glob
import os
import subprocess
import sys

from common import DEFAULT_CONFIG, load_config, log

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
TRAINING = os.path.join(REPO, "lfmc_model", "scripts", "training")


def run(cmd, cwd):
    log("running: " + " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--run-tag", default="sentinel_forest")
    args = parser.parse_args()
    cfg = load_config(args.config)
    t = cfg["train"]
    input_dir = os.path.join(cfg["paths"]["work_dir"], "inputs", "sentinel")
    runs_dir = os.path.join(cfg["paths"]["work_dir"], "runs")
    fold_info = os.path.join(runs_dir, "fold_info_sentinel.json")
    os.makedirs(runs_dir, exist_ok=True)

    if not os.path.exists(fold_info):
        run([sys.executable, "-u", "generate_longweather_fold_info.py",
             "--input-data-dir", input_dir, "--out-path", fold_info], TRAINING)
    else:
        log(f"reusing {fold_info}")

    run([
        sys.executable, "-u", "train_multitarget_longweather_vvvh.py",
        "--input_data_dir", input_dir,
        "--save_dir", runs_dir,
        "--model_family", "multisource_fusion",
        "--num_tasks", "1",
        "--task_weight_type", "default",
        "--batch_size", str(t["batch_size"]),
        "--lr", str(t["lr"]),
        "--val_split", str(t["val_split"]),
        "--warmup_epochs", str(t["warmup_epochs"]),
        "--scheduler_t_max", str(t["scheduler_t_max"]),
        "--adam_wd", str(t["adam_wd"]),
        "--dropout", str(t["dropout"]),
        "--weather_kernel_size", str(t["weather_kernel_size"]),
        "--weather_d_model", str(t["weather_d_model"]),
        "--weather_max_dilation", str(t["weather_max_dilation"]),
        "--modis_d_model", str(t["modis_d_model"]),
        "--static_d_model", str(t["static_d_model"]),
        "--common_d_model", str(t["common_d_model"]),
        "--fold_info_in", fold_info,
        "--run_tag", args.run_tag,
    ], TRAINING)

    run_dirs = sorted(glob.glob(os.path.join(runs_dir, f"*_{args.run_tag}")), key=os.path.getmtime)
    log(f"run directory for finetune_nisar.py: {run_dirs[-1]}")


if __name__ == "__main__":
    main()

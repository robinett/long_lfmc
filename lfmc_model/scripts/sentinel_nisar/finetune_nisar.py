#!/usr/bin/env python3
"""Transfer the Sentinel-1 forest LFMC models to NISAR, fold by fold.

For each cross-validation fold of the Sentinel run, NISAR samples at that fold's test sites are the
test set, so no test site was seen in Sentinel training or in fine-tuning. Remaining NISAR sites are
split into fine-tune train/validation sites. Four variants are scored on every fold:

  zero_shot  Sentinel model as-is, HH/HV and MODIS LAI standardised with NISAR training statistics
  proj_only  only the sequence input projection is trained (HH/HV columns re-initialised)
  finetune   input projection, sequence encoder, fusion transformer and head trained; encoders listed
             under finetune.freeze in the config stay frozen (HH/HV columns re-initialised)
  scratch    same architecture trained on NISAR only

Writes metrics.csv, predictions.csv and the fine-tuned weights to <work_dir>/finetune/<run name>/.
"""

import argparse
import copy
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from common import DEFAULT_CONFIG, load_config, log

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.append(os.path.join(REPO, "lfmc_model", "models", "multisource_fusion"))
sys.path.append(os.path.join(REPO, "lfmc_model", "scripts", "training"))
from multisource_fusion_model import LFMCMultiSourceFusion  # noqa: E402
from train_multitarget_longweather_vvvh import _load_fold_locs_json, load_data, mask_location_data_fast  # noqa: E402

SAR_CHANNELS = [0, 1]
# HH/HV and MODIS LAI have no Sentinel-run statistics; they are standardised with the NISAR training set
NISAR_STAT_CHANNELS = [0, 1, 2]
# same rule as train_multitarget_longweather_vvvh.py: fraction-like inputs are not standardised
SKIP_NORM = ["_sin", "_cos", "lag", "zone", "barren", "crops", "forest", "developed", "grass", "other",
             "shrub", "water", "wetlands"]
VARIANTS = ["zero_shot", "proj_only", "finetune", "scratch"]


def build_model(cfg, dims):
    t = cfg["train"]
    return LFMCMultiSourceFusion(
        short_input_dim=dims[0], static_input_dim=dims[2], long_input_dim=dims[1],
        weather_d_model=t["weather_d_model"], modis_d_model=t["modis_d_model"],
        static_d_model=t["static_d_model"], common_d_model=t["common_d_model"],
        weather_kernel_size=t["weather_kernel_size"], weather_max_dilation=t["weather_max_dilation"],
        dropout=t["dropout"], num_task_weights=1,
    )


def best_checkpoint(fold_dir):
    ckpts = glob.glob(os.path.join(fold_dir, "model_epoch*.pt"))
    if not ckpts:
        raise FileNotFoundError(f"No checkpoints in {fold_dir}")
    # the trainer only saves on validation improvement, so the highest epoch is the best one
    return max(ckpts, key=lambda p: int(re.search(r"model_epoch(\d+)\.pt$", p).group(1)))


def normalise(x, mean, std, names):
    x = x.clone()
    for v, name in enumerate(names):
        if any(k in name for k in SKIP_NORM):
            continue
        x[..., v] = (x[..., v] - mean[v]) / std[v]
    return x


def site_split(info, frac, seed):
    sites = info[["latitude", "longitude"]].round(6).drop_duplicates().to_numpy()
    rng = np.random.default_rng(seed)
    n_val = max(1, int(round(frac * len(sites))))
    val_sites = sites[rng.permutation(len(sites))[:n_val]]
    key = info[["latitude", "longitude"]].round(6).to_numpy()
    is_val = (key[:, None, :] == val_sites[None, :, :]).all(axis=2).any(axis=1)
    return ~is_val, is_val


def predict(model, tensors, device):
    model.eval()
    out = []
    with torch.no_grad():
        for xs, xl, xst in DataLoader(TensorDataset(*tensors), batch_size=512):
            out.append(model(xs.to(device), xl.to(device), xst.to(device))["mu_insitu"].cpu())
    return torch.cat(out).numpy()


def train(model, train_t, val_t, param_groups, fcfg, device):
    opt = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(*train_t), batch_size=fcfg["batch_size"], shuffle=True,
                        generator=torch.Generator().manual_seed(fcfg["seed"]))
    best, best_state, bad = np.inf, None, 0
    for epoch in range(fcfg["max_epochs"]):
        model.train()
        for xs, xl, xst, y in loader:
            opt.zero_grad()
            pred = model(xs.to(device), xl.to(device), xst.to(device))["mu_insitu"]
            loss = nn.functional.mse_loss(pred, y.to(device))
            loss.backward()
            opt.step()
        val_rmse = float(np.sqrt(np.mean((predict(model, val_t[:3], device) - val_t[3].numpy()) ** 2)))
        if val_rmse < best:
            best, best_state, bad = val_rmse, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
        if epoch % 10 == 0 or bad == 0:
            log(f"    epoch {epoch}: val RMSE (standardised) {val_rmse:.4f}, best {best:.4f}")
        if bad >= fcfg["patience"]:
            break
    model.load_state_dict(best_state)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sentinel_run_dir", help="Training output directory holding fold_info.json and fold_*/")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    args = parser.parse_args()
    cfg = load_config(args.config)
    fcfg = cfg["finetune"]
    torch.manual_seed(fcfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    nisar_dir = os.path.join(cfg["paths"]["work_dir"], "inputs", "nisar")
    x_short, x_long, x_static, y, source, info, strat = load_data(nisar_dir)
    with open(os.path.join(nisar_dir, "var_names.json")) as f:
        var_names = json.load(f)
    dims = (x_short.shape[-1], x_long.shape[-1], x_static.shape[-1])
    fold_locs = _load_fold_locs_json(os.path.join(args.sentinel_run_dir, "fold_info.json"))
    run_name = os.path.basename(os.path.normpath(args.sentinel_run_dir))
    out_dir = os.path.join(cfg["paths"]["work_dir"], "finetune", run_name)
    os.makedirs(out_dir, exist_ok=True)
    log(f"NISAR samples {len(info):,} at {info[['latitude', 'longitude']].drop_duplicates().shape[0]:,} cells; "
        f"{len(fold_locs)} folds from {args.sentinel_run_dir}; device {device}")

    metrics, preds = [], []
    for fold, locs in fold_locs.items():
        fold_dir = os.path.join(args.sentinel_run_dir, f"fold_{fold}")
        (te_s, te_l, te_st, te_y, _, te_info, _,
         re_s, re_l, re_st, re_y, _, re_info, _) = mask_location_data_fast(
            np.asarray(locs), x_short, x_long, x_static, y, source, info, strat)
        if len(te_info) == 0:
            log(f"fold {fold}: no NISAR samples at test sites, skipping")
            continue
        tr_mask, va_mask = site_split(re_info, fcfg["val_fraction"], fcfg["seed"] + int(fold))
        tr_mask, va_mask = torch.from_numpy(tr_mask), torch.from_numpy(va_mask)
        if int(tr_mask.sum()) == 0 or int(va_mask.sum()) == 0:
            log(f"fold {fold}: too few NISAR sites outside the test fold to fine-tune, skipping")
            continue
        log(f"fold {fold}: NISAR test {len(te_info):,}, fine-tune train {int(tr_mask.sum()):,}, "
            f"val {int(va_mask.sum()):,}")

        with open(os.path.join(fold_dir, "norm_params.json")) as f:
            norm = json.load(f)
        short_mean = np.array(norm["train_short_mean"])
        short_std = np.array(norm["train_short_std"])
        tr_new = re_s[tr_mask][..., NISAR_STAT_CHANNELS].reshape(-1, len(NISAR_STAT_CHANNELS)).numpy()
        short_mean[NISAR_STAT_CHANNELS] = tr_new.mean(axis=0)
        short_std[NISAR_STAT_CHANNELS] = tr_new.std(axis=0)
        lfmc_mean, lfmc_std = norm["lfmc_mean"], norm["lfmc_std"]

        def prep(s, l, st, yy):
            return (
                normalise(s, short_mean, short_std, var_names["short_vars"]),
                normalise(l, norm["train_long_mean"], norm["train_long_std"], var_names["long_vars"]),
                normalise(st, norm["train_static_mean"], norm["train_static_std"], var_names["static_vars"]),
                ((yy.reshape(-1) - lfmc_mean) / lfmc_std).float(),
            )

        train_t = prep(re_s[tr_mask], re_l[tr_mask], re_st[tr_mask], re_y[tr_mask])
        val_t = prep(re_s[va_mask], re_l[va_mask], re_st[va_mask], re_y[va_mask])
        test_t = prep(te_s, te_l, te_st, te_y)
        pretrained = torch.load(best_checkpoint(fold_dir), map_location=device, weights_only=False)

        for variant in VARIANTS:
            log(f"fold {fold}: {variant}")
            model = build_model(cfg, dims).to(device)
            if variant != "scratch":
                model.load_state_dict(pretrained)
            proj = model.modis_encoder.input_proj
            if variant in ("proj_only", "finetune"):
                with torch.no_grad():
                    fresh = nn.Linear(proj.in_features, proj.out_features).to(device)
                    proj.weight[:, SAR_CHANNELS] = fresh.weight[:, SAR_CHANNELS]
            if variant == "proj_only":
                for p in model.parameters():
                    p.requires_grad_(False)
                for p in proj.parameters():
                    p.requires_grad_(True)
                groups = [{"params": list(proj.parameters()), "lr": fcfg["input_proj_lr"]}]
            elif variant == "finetune":
                for name in fcfg["freeze"]:
                    for p in getattr(model, name).parameters():
                        p.requires_grad_(False)
                proj_ids = {id(p) for p in proj.parameters()}
                rest = [p for p in model.parameters() if p.requires_grad and id(p) not in proj_ids]
                groups = [{"params": list(proj.parameters()), "lr": fcfg["input_proj_lr"]},
                          {"params": rest, "lr": fcfg["lr"]}]
            elif variant == "scratch":
                groups = [{"params": list(model.parameters()), "lr": cfg["train"]["lr"]}]
            if variant != "zero_shot":
                model = train(model, train_t, val_t, groups, fcfg, device)
                torch.save(model.state_dict(), os.path.join(out_dir, f"fold_{fold}_{variant}.pt"))

            pred = predict(model, test_t[:3], device) * lfmc_std + lfmc_mean
            true = te_y.reshape(-1).numpy()
            err = pred - true
            row = {
                "fold": fold, "variant": variant, "n_test": len(true),
                "n_test_sites": te_info[["latitude", "longitude"]].drop_duplicates().shape[0],
                "rmse": float(np.sqrt(np.mean(err ** 2))), "mae": float(np.mean(np.abs(err))),
                "bias": float(np.mean(err)),
                "r2": float(1 - np.sum(err ** 2) / np.sum((true - true.mean()) ** 2)) if len(true) > 1 else np.nan,
            }
            metrics.append(row)
            log(f"fold {fold} {variant}: RMSE {row['rmse']:.2f}, MAE {row['mae']:.2f}, R2 {row['r2']:.3f}")
            preds.append(te_info[["date", "latitude", "longitude", "species", "landcover"]].assign(
                fold=fold, variant=variant, lfmc=true, pred=pred))

        pd.DataFrame(metrics).to_csv(os.path.join(out_dir, "metrics.csv"), index=False)
        pd.concat(preds).to_csv(os.path.join(out_dir, "predictions.csv"), index=False)

    m = pd.DataFrame(metrics)
    p = pd.concat(preds)
    pooled = p.groupby("variant").apply(
        lambda d: pd.Series({"rmse": np.sqrt(np.mean((d.pred - d.lfmc) ** 2)), "mae": np.mean(np.abs(d.pred - d.lfmc)),
                             "r2": 1 - np.sum((d.pred - d.lfmc) ** 2) / np.sum((d.lfmc - d.lfmc.mean()) ** 2),
                             "n": len(d)}),
        include_groups=False,
    )
    pooled.to_csv(os.path.join(out_dir, "metrics_pooled.csv"))
    log(f"pooled test metrics over {m['fold'].nunique()} folds:\n{pooled.round(3).to_string()}")
    log(f"wrote {out_dir}")


if __name__ == "__main__":
    main()

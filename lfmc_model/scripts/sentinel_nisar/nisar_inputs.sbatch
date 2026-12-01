#!/usr/bin/env bash
#SBATCH --job-name=sn_nisar_inputs
#SBATCH --partition=serc
#SBATCH --time=4:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=logs/nisar_inputs_%j.out
# MODIS LAI and the pulled NISAR HH/HV (paths.nisar_dir, from pull_nisar.py) at sample cells -> NISAR tensors.
# Run after build_inputs.sbatch. Submit from this directory: sbatch nisar_inputs.sbatch

set -euo pipefail
ENV_ACTIVATE=/home/users/trobinet/uv_activations/activate_lfmc_model_py312.sh

cd "$SLURM_SUBMIT_DIR"
source "$ENV_ACTIVATE"
python -u build_site_cache.py --only modis_lai nisar
python -u build_dataset.py nisar

#!/usr/bin/env bash
#SBATCH --job-name=sn_nisar_inputs
#SBATCH --partition=serc
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=logs/nisar_inputs_%j.out
# MODIS LAI and NISAR GCOV HH/HV at sample cells (NISAR streamed from Earthdata; needs ~/.netrc) -> NISAR tensors.
# Run after build_inputs.sbatch. Submit from this directory: sbatch nisar_inputs.sbatch

set -euo pipefail
ENV_ACTIVATE=/home/users/trobinet/uv_activations/activate_lfmc_model_py312.sh

cd "$SLURM_SUBMIT_DIR"
source "$ENV_ACTIVATE"
python -u build_site_cache.py --only modis_lai
python -u extract_nisar_at_sites.py
python -u build_dataset.py nisar

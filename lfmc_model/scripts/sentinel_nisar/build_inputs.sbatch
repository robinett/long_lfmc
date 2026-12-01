#!/usr/bin/env bash
#SBATCH --job-name=sn_build_inputs
#SBATCH --partition=serc
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=logs/build_inputs_%j.out
# Sample index -> site cache (static, PRISM, SAR, LAI) -> Sentinel training tensors.
# Submit from this directory: sbatch build_inputs.sbatch

set -euo pipefail
ENV_ACTIVATE=/home/users/trobinet/uv_activations/activate_lfmc_model_py312.sh

cd "$SLURM_SUBMIT_DIR"
source "$ENV_ACTIVATE"
python -u build_sample_index.py
python -u build_site_cache.py --only static prism sar lai
python -u build_dataset.py sentinel

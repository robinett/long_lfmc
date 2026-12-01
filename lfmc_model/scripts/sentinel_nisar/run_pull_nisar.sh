#!/usr/bin/env bash
# Pull NISAR GCOV HH/HV coincident with NFMD forest samples into ~/data/longlfmc/nisar on the
# workstation (needs ~/.netrc for Earthdata). No transfer to oak; copy the directory there afterwards.
# Usage: run_pull_nisar.sh
# Resumable: granules already pulled are skipped; re-run to add newly published granules.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=/home/mitchhung/mamba/envs/sentinel-nisar/bin/python
CONFIG="$HERE/config_workstation.yaml"

"$PY" -u "$HERE/pull_nisar.py" --config "$CONFIG"

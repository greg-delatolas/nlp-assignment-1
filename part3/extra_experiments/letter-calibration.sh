#!/bin/bash
#SBATCH --job-name=letter-calibration
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=01:00:00

# Submit from the repository root with sbatch part3/extra_experiments/letter-calibration.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source .venv/bin/activate

exec python -u part3/extra_experiments/letter_calibration.py "$@" --device cuda

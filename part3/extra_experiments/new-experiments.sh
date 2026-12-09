#!/bin/bash
#SBATCH --job-name=emotion-extra
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=02:00:00

# Submit from the repository root: sbatch part3/extra_experiments/new-experiments.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source .venv/bin/activate

experiment=part3/extra_experiments
# The hint run can proceed even if some saved predictions are missing.
status=0
python -u "$experiment/saved_predictions.py" --analysis all || status=$?
python -u "$experiment/letter_calibration.py" --experiment hints --device cuda || status=$?
exit "$status"

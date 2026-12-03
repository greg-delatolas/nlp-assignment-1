#!/bin/bash
#SBATCH --job-name=earlier-models
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G

# Submit from the repository root, where the project virtual environment lives.
set -e
cd "${SLURM_SUBMIT_DIR:-$PWD}"
exec .venv/bin/python -u part3/earlier_models.py "$@"

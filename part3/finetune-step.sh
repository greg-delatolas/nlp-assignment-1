#!/bin/bash
#SBATCH --time=02:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1

# One step of the fine-tuning pipeline. Submit all steps with: bash part3/run-finetuning.sh

PROJECT_HOME=/home/scur0726/nlp1/nlp-assignment-1
cd "${PROJECT_HOME}" || { echo "Cannot cd to ${PROJECT_HOME}"; exit 1; }
source "${PROJECT_HOME}/.venv/bin/activate" || exit 1

python3 part3/finetune_step.py "$@"

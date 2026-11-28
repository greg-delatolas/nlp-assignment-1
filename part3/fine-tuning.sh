#!/bin/bash
#SBATCH --time=02:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1

date '+[%H:%M:%S-%d/%m/%y]'

# Run from the repository root so the relative part3/ paths work wherever sbatch was called from
PROJECT_HOME=/home/scur0726/nlp1/nlp-assignment-1
cd "${PROJECT_HOME}" || { echo "Cannot cd to ${PROJECT_HOME}"; exit 1; }

# Dataset selection: pass --emotions for the emotion project (see part3/dataset_config.sh)
source part3/dataset_config.sh "$@" || { echo "Could not load part3/dataset_config.sh (did you git pull?)"; exit 1; }

FOLD=0
MODEL_NAME="${MODEL_NAME:-qwen-0.5b-instruct}"
INPUT_PATH="${DATA_DIR}/cross_validation_sets.pkl"
OUTPUT_DIR="${LORA_OUTPUT_DIR}"

echo "Activating environment"
#Add the path to the virtual environment you have created
source /home/scur0726/nlp1/nlp-assignment-1/.venv/bin/activate

echo "Starting fine-tuning"
python3 ${UTILS_DIR}/fine_tuning.py \
  --model_name "${MODEL_NAME}" \
  --input_path "${INPUT_PATH}" \
  --output_dir "${OUTPUT_DIR}" \
  --use_bf16 \
  --per_device_train_batch_size 64 \
  --per_device_eval_batch_size 64 \
  "${TASK_ARGS[@]}"

date '+[%H:%M:%S-%d/%m/%y]'

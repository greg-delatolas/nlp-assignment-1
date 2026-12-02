#!/bin/bash
#SBATCH --time=02:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1

date '+[%H:%M:%S-%d/%m/%y]'

# Run from the repository root: the folder the job was submitted from (the current folder outside Slurm)
PROJECT_HOME="${SLURM_SUBMIT_DIR:-$PWD}"
cd "${PROJECT_HOME}" || { echo "Cannot cd to ${PROJECT_HOME}"; exit 1; }
if [[ ! -f part3/dataset_config.sh ]]; then
  echo "Submit this job from the repository root (submitted from ${PROJECT_HOME})"; exit 1
fi

source "${PROJECT_HOME}/.venv/bin/activate" || exit 1
TRAINING_ONLY=true
source part3/dataset_config.sh "$@" || { echo "Could not load part3/dataset_config.sh (did you git pull?)"; exit 1; }

# The configurable trainer accepts the same instruction and answers as generation.
if [[ -n "$PROMPT_KEY" || "$NUM_EXAMPLES_PER_CLASS" != 0 ]]; then
  UTILS_DIR=part3/utils2
fi
MODEL_NAME="${MODEL_NAME:-qwen-0.5b-instruct}"
INPUT_PATH="${DATA_DIR}/cross_validation_sets.pkl"
if [[ "$SPLIT" == tuning ]]; then
  INPUT_PATH="${DATA_DIR}/tuning_set.pkl"
  TRAIN_ARGS+=(--eval_strategy epoch)   # validation loss, on the tuning split only
fi
if [[ -n "$RUN_NAME" ]]; then TRAIN_ARGS+=(--no_overwrite); fi
if [[ -n "$FOLD" ]]; then TRAIN_ARGS+=(--fold "$FOLD"); fi
OUTPUT_DIR="${LORA_OUTPUT_DIR}"

echo "Starting fine-tuning"
python3 ${UTILS_DIR}/fine_tuning.py \
  --model_name "${MODEL_NAME}" \
  --input_path "${INPUT_PATH}" \
  --output_dir "${OUTPUT_DIR}" \
  --use_bf16 \
  --per_device_train_batch_size "${TRAIN_BATCH_SIZE}" \
  --per_device_eval_batch_size 64 \
  "${TRAIN_ARGS[@]}" "${TASK_ARGS[@]}" || exit $?

date '+[%H:%M:%S-%d/%m/%y]'

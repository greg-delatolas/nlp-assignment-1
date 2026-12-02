#!/bin/bash
#SBATCH --time=00:30:00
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
source part3/dataset_config.sh "$@" || { echo "Could not load part3/dataset_config.sh (did you git pull?)"; exit 1; }

#Change the directories to correspond to the ones you have saved the project and data
MODEL_NAME="${MODEL_NAME:-qwen-0.5b-instruct}"
FOLD=0
if [[ "$CLASSIFICATION_FLAGS" == true || "$UTILS_DIR" == part3/utils2 || -n "${INPUT_PARAPHRASED_PATH:-}" ]]; then
  UTILS_DIR=part3/utils2
  TASK_ARGS+=(--paraphrase_training_path "${DATA_DIR}/cross_validation_sets.pkl")
fi

INPUT_PARAPHRASED_PATH="${INPUT_PARAPHRASED_PATH:-${DATA_DIR}/paraphrases/DipperParaphraser/${FOLD}/paraphrases_for_generation.pkl}"
OUTPUT_PARAPHRASED_PATH=$(prediction_directory --split paraphrases) || exit 1

echo "Executing python script"
# Generating the in-distribution paraphrased predictions
python3 ${UTILS_DIR}/generate.py \
  --instruction_type "${INSTRUCTION_TYPE}" \
  --model_name "${MODEL_NAME}" \
  --fold "${FOLD}" \
  --input_path "${INPUT_PARAPHRASED_PATH}" \
  --output_path "${OUTPUT_PARAPHRASED_PATH}" \
  "${TASK_ARGS[@]}" || exit $?

date '+[%H:%M:%S-%d/%m/%y]'

#!/bin/bash
#SBATCH --time=01:30:00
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
DEFAULT_EXAMPLES_PER_CLASS=1
OOD_SCRIPT=true
source part3/dataset_config.sh "$@" || { echo "Could not load part3/dataset_config.sh (did you git pull?)"; exit 1; }

#Change the directories to correspond to the ones you have saved the project and data
MODEL_NAME="${MODEL_NAME:-qwen-0.5b-instruct}"
INPUT_OOD_PATH="${DATA_DIR}/${OOD_FILE}"
if [[ ! -f "$INPUT_OOD_PATH" ]]; then
  echo "${INPUT_OOD_PATH} not found (create it with: python part3/create_datasets.py --emotions --normalised_ood, or --typos)" >&2
  exit 1
fi
OUTPUT_OOD_PATH=$(prediction_directory --split "${OOD_SPLIT}") || exit 1

echo "Executing python script"
# In order to generate the out-of-distribution predictions
python3 ${UTILS_DIR}/generate.py \
  --instruction_type "${INSTRUCTION_TYPE}" \
  --model_name "${MODEL_NAME}" \
  --input_path "${INPUT_OOD_PATH}" \
  --output_path "${OUTPUT_OOD_PATH}" \
  "${TASK_ARGS[@]}" || exit $?

date '+[%H:%M:%S-%d/%m/%y]'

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
USES_ADAPTER=true
OOD_SCRIPT=true
source part3/dataset_config.sh "$@" || { echo "Could not load part3/dataset_config.sh (did you git pull?)"; exit 1; }

#Change the directories to correspond to the ones you have saved the project and data
if [[ "$SPLIT" != cv ]]; then
  echo "The OOD set is always evaluated with the CV adapters: leave out --split" >&2
  exit 1
fi
# The OOD set is stored as fold 0. Named runs evaluate every fold's adapter on it, or only the one
# given with --fold. Other runs only evaluate the fold 0 adapter, as before.
FOLD_ARGS=(--fold 0)
if [[ -n "$RUN_NAME" || -n "$FOLD" ]]; then
  FOLD_ARGS+=(--adapter_folds ${FOLD:-0 1 2 3 4})
fi
MODEL_NAME="${MODEL_NAME:-qwen-0.5b-instruct-ft-lora}"
INPUT_OOD_PATH="${DATA_DIR}/${OOD_FILE}"
if [[ ! -f "$INPUT_OOD_PATH" ]]; then
  echo "${INPUT_OOD_PATH} not found (create it with: python part3/create_datasets.py --emotions --normalised_ood, or --typos)" >&2
  exit 1
fi
OUTPUT_OOD_PATH=$(prediction_directory --split "${OOD_SPLIT}" --use_adapter) || exit 1

echo "Executing python script"

# In order to generate the out-of-distribution predictions
python3 ${UTILS_DIR}/generate.py \
  "${FOLD_ARGS[@]}" \
  --instruction_type "${INSTRUCTION_TYPE}" \
  --model_name "${MODEL_NAME}" \
  --input_path "${INPUT_OOD_PATH}" \
  --output_path "${OUTPUT_OOD_PATH}" \
  --adapter_path "${ADAPTER_PATH}" \
  "${TASK_ARGS[@]}" || exit $?

date '+[%H:%M:%S-%d/%m/%y]'

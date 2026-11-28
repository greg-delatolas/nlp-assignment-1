#!/bin/bash
#SBATCH --time=01:30:00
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

#Change the directories to correspond to the ones you have saved the project and data
FOLD=0
INSTRUCTION_TYPE="0-shot"
MODEL_NAME="${MODEL_NAME:-qwen-0.5b-instruct-ft-lora}"
INPUT_OOD_PATH="${DATA_DIR}/ood_set.pkl"
OUTPUT_OOD_PATH="${PRED_DIR}/ood"

echo "Activating environment"
#Add the path to the virtual environment you have created
source /home/scur0726/nlp1/nlp-assignment-1/.venv/bin/activate

echo "Executing python script"

# In order to generate the out-of-distribution predictions
python3 ${UTILS_DIR}/generate.py \
  --fold "${FOLD}" \
  --instruction_type "${INSTRUCTION_TYPE}" \
  --model_name "${MODEL_NAME}" \
  --input_path "${INPUT_OOD_PATH}" \
  --output_path "${OUTPUT_OOD_PATH}" \
  --adapter_path "${ADAPTER_PATH}" \
  "${TASK_ARGS[@]}"

date '+[%H:%M:%S-%d/%m/%y]'

#!/bin/bash
#SBATCH --time=02:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1

# 0-shot emotion classification with OpenJev (an NLI classifier, not a text generator):
#     sbatch part3/openjev-0-shot.sh --emotions
#     sbatch part3/openjev-0-shot.sh --emotions --model_name AlexWortega/openjev/qwen3.5-2b-nli-v5

date '+[%H:%M:%S-%d/%m/%y]'

# Run from the repository root so the relative part3/ paths work wherever sbatch was called from
PROJECT_HOME=/home/scur0726/nlp1/nlp-assignment-1
cd "${PROJECT_HOME}" || { echo "Cannot cd to ${PROJECT_HOME}"; exit 1; }

source "${PROJECT_HOME}/.venv/bin/activate" || exit 1
source part3/dataset_config.sh "$@" || { echo "Could not load part3/dataset_config.sh (did you git pull?)"; exit 1; }

if [[ "$EMOTIONS" != true ]]; then
  echo "OpenJev is only set up for the emotion dataset: add --emotions" >&2
  exit 1
fi
if [[ "$CLASSIFICATION_FLAGS" == true ]]; then
  echo "OpenJev has no prompt, answer format, demonstrations or temperature: use only --emotions and --model_name" >&2
  exit 1
fi

MODEL_NAME="${MODEL_NAME:-AlexWortega/openjev/qwen3.5-4b-nli-v5}"
ANSWER_FORMAT=class_name   # it chooses between class names, so save next to the other class-name runs
INPUT_ID_PATH="${DATA_DIR}/cross_validation_sets.pkl"
OUTPUT_ID_PATH=$(prediction_directory) || exit 1

echo "Executing python script"
python3 ${UTILS_DIR}/openjev_classify.py \
  --model_name "${MODEL_NAME}" \
  --input_path "${INPUT_ID_PATH}" \
  --output_path "${OUTPUT_ID_PATH}" || exit $?

date '+[%H:%M:%S-%d/%m/%y]'

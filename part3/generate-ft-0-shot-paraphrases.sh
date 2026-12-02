#!/bin/bash
#SBATCH --time=00:30:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1

# Classify the paraphrases with a fine-tuned model. The paraphrases come from fold 0's validation texts,
# so they are classified with the fold 0 adapter, which was not trained on them:
#     sbatch part3/generate-ft-0-shot-paraphrases.sh --emotions --model_name qwen-0.5b-instruct \
#         --prompt prompt1 --answer_format class_name --run_name final
# Create the paraphrases first with part3/paraphrase.sh.

date '+[%H:%M:%S-%d/%m/%y]'

# Run from the repository root: the folder the job was submitted from (the current folder outside Slurm)
PROJECT_HOME="${SLURM_SUBMIT_DIR:-$PWD}"
cd "${PROJECT_HOME}" || { echo "Cannot cd to ${PROJECT_HOME}"; exit 1; }
if [[ ! -f part3/dataset_config.sh ]]; then
  echo "Submit this job from the repository root (submitted from ${PROJECT_HOME})"; exit 1
fi

source "${PROJECT_HOME}/.venv/bin/activate" || exit 1
USES_ADAPTER=true
source part3/dataset_config.sh "$@" || { echo "Could not load part3/dataset_config.sh (did you git pull?)"; exit 1; }

if [[ "$SPLIT" != cv ]]; then
  echo "Paraphrases are classified with the fold 0 CV adapter: leave out --split" >&2
  exit 1
fi
if [[ -n "$FOLD" && "$FOLD" != 0 ]]; then
  echo "The paraphrases come from fold 0, so only the fold 0 adapter can be used" >&2
  exit 1
fi

MODEL_NAME="${MODEL_NAME:-qwen-0.5b-instruct-ft-lora}"
UTILS_DIR=part3/utils2   # supports adapters for paraphrase files
INPUT_PARAPHRASED_PATH="${INPUT_PARAPHRASED_PATH:-${DATA_DIR}/paraphrases/DipperParaphraser/0/paraphrases_for_generation.pkl}"
if [[ ! -f "$INPUT_PARAPHRASED_PATH" ]]; then
  echo "${INPUT_PARAPHRASED_PATH} not found: create the paraphrases first with part3/paraphrase.sh" >&2
  exit 1
fi
OUTPUT_PARAPHRASED_PATH=$(prediction_directory --split paraphrases --use_adapter) || exit 1

echo "Executing python script"
python3 ${UTILS_DIR}/generate.py \
  --instruction_type "${INSTRUCTION_TYPE}" \
  --model_name "${MODEL_NAME}" \
  --fold 0 \
  --input_path "${INPUT_PARAPHRASED_PATH}" \
  --output_path "${OUTPUT_PARAPHRASED_PATH}" \
  --adapter_path "${ADAPTER_PATH}" \
  --paraphrase_training_path "${DATA_DIR}/cross_validation_sets.pkl" \
  "${TASK_ARGS[@]}" || exit $?

date '+[%H:%M:%S-%d/%m/%y]'

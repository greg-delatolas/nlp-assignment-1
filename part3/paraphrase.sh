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
PARAPHRASE_ONLY=true
source part3/dataset_config.sh "$@" || { echo "Could not load part3/dataset_config.sh (did you git pull?)"; exit 1; }

FOLD=0  
PARAPHRASE_MODEL="${MODEL_NAME:-DipperParaphraser}"
INPUT_PATH="${DATA_DIR}/cross_validation_sets.pkl"
OUTPUT_PATH="${DATA_DIR}/paraphrases"
NUM_SAMPLES_PER_CLASS=100

if [[ "${PARAPHRASE_MODEL}" == "DipperParaphraser" || "${PARAPHRASE_MODEL}" == "kalpeshk2011/dipper-paraphraser-xxl" ]]; then
  export HF_HOME=${HF_HOME:-/projects/0/gusr0466/eilia/hf_cache}
  export NLTK_DATA=${NLTK_DATA:-/projects/0/gusr0466/eilia/nltk_data}
  PARAPHRASE_MODEL="DipperParaphraser"
  huggingface-cli download kalpeshk2011/dipper-paraphraser-xxl --max-workers 1
fi

echo "Starting paraphrasing"
python3 ${UTILS_DIR}/paraphrase.py \
  --paraphrase_model "${PARAPHRASE_MODEL}" \
  --fold "${FOLD}" \
  --input_path "${INPUT_PATH}" \
  --output_path "${OUTPUT_PATH}" \
  --num_samples_per_class "${NUM_SAMPLES_PER_CLASS}" || exit $?

date '+[%H:%M:%S-%d/%m/%y]'

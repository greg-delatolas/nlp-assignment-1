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

# Usage from part3: sbatch paraphrase.sh [--emotions] [--model_name MODEL]
source part3/dataset_config.sh "$@" || { echo "Could not load part3/dataset_config.sh (did you git pull?)"; exit 1; }

FOLD=0  
PARAPHRASE_MODEL="${MODEL_NAME:-DipperParaphraser}"
INPUT_PATH="${DATA_DIR}/cross_validation_sets.pkl"
OUTPUT_PATH="${DATA_DIR}/paraphrases"
NUM_SAMPLES_PER_CLASS=100

echo "Activating environment"
#Add the path to the virtual environment you have created
source /home/scur0726/nlp1/nlp-assignment-1/.venv/bin/activate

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
  --num_samples_per_class "${NUM_SAMPLES_PER_CLASS}"

date '+[%H:%M:%S-%d/%m/%y]'

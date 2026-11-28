#!/bin/bash
# Shared dataset selection, sourced by every part3 job script:
#     source part3/dataset_config.sh "$@"
# Run job scripts from the repository root:
#     sbatch part3/<script>.sh              # AG News  (tutorial): part3/utils,  part3/data
#     sbatch part3/<script>.sh --emotions   # emotion  (project):  part3/utils2, part3/data/emotion
# Create the datasets first with: python part3/create_datasets.py [--emotions]

EMOTIONS=false
for arg in "$@"; do
  case "${arg}" in
    --emotions) EMOTIONS=true ;;
    *) echo "Unknown argument '${arg}' (only --emotions is supported)"; exit 1 ;;
  esac
done

if [[ "${EMOTIONS}" == true ]]; then
  DATASET="emotion"
  UTILS_DIR="part3/utils2"
  DATA_DIR="part3/data/emotion"
  PRED_DIR="part3/predictions/emotion"
  LORA_OUTPUT_DIR="part3/lora-models/emotion"   # where fine-tuning saves adapters
  ADAPTER_PATH="${LORA_OUTPUT_DIR}"              # where ft generation loads them from
  # Extra arguments only utils2 understands (label ids 0..5 in this order)
  TASK_ARGS=(--class_names sadness joy love anger fear surprise
             --task_description "You are a bot that predicts the emotion expressed in a text.")
else
  DATASET="ag_news"
  UTILS_DIR="part3/utils"
  DATA_DIR="part3/data"
  PRED_DIR="part3/predictions"
  LORA_OUTPUT_DIR="part3/lora-models"
  ADAPTER_PATH="/projects/0/gusr0466/eilia/lora-models"  # course-provided AG News adapters
  TASK_ARGS=()
fi

if [[ ! -d "${UTILS_DIR}" ]]; then
  echo "${UTILS_DIR} not found: submit the job from the repository root"; exit 1
fi
echo "Dataset: ${DATASET} | utils: ${UTILS_DIR} | data: ${DATA_DIR} | predictions: ${PRED_DIR}"

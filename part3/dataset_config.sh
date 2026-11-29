#!/bin/bash
# Shared dataset selection, sourced by every part3 job script:
#     source part3/dataset_config.sh "$@"
# Run job scripts from the repository root:
#     sbatch part3/<script>.sh              # AG News  (tutorial): part3/utils,  part3/data
#     sbatch part3/<script>.sh --emotions   # emotion  (project):  part3/utils2, part3/data/emotion
#     sbatch part3/generate-few-shot.sh --emotions --model_name google/gemma-3-1b-it
# Create the datasets first with: python part3/create_datasets.py [--emotions]

PROMPT_KEY=""
NUM_EXAMPLES_PER_CLASS=1
EMOTIONS=false
while (( $# )); do
  case "$1" in
    --emotions)
      EMOTIONS=true
      shift
      ;;
    --prompt)
      if [[ "${ALLOW_PROMPT:-false}" != true ]]; then
        echo "--prompt is supported by generate-0-shot.sh and generate-few-shot.sh" >&2
        exit 1
      fi
      if [[ -z "${2:-}" || "$2" == --* ]]; then
        echo "--prompt requires a key from part3/prompts.json" >&2
        exit 1
      fi
      PROMPT_KEY="$2"
      shift 2
      ;;
    --num_examples_per_class)
      if [[ "${ALLOW_FEW_SHOT_COUNT:-false}" != true ]]; then
        echo "--num_examples_per_class applies only to few-shot generation" >&2
        exit 1
      fi
      if [[ ! "${2:-}" =~ ^[1-9][0-9]*$ ]]; then
        echo "--num_examples_per_class requires a positive integer" >&2
        exit 1
      fi
      NUM_EXAMPLES_PER_CLASS="$2"
      shift 2
      ;;
    --model_name)
      if [[ -z "${2:-}" || "$2" == --* ]]; then
        echo "--model_name requires a model ID or checkpoint path" >&2
        exit 1
      fi
      MODEL_NAME="$2"
      shift 2
      ;;
    *) echo "Unknown argument '$1'" >&2; exit 1 ;;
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
  # utils2 also provides the AG News task defaults and accepts arbitrary model IDs.
  if [[ -n "${MODEL_NAME:-}" ]]; then
    UTILS_DIR="part3/utils2"
    if [[ "${MODEL_NAME}" != "qwen-0.5b-instruct-ft-lora" ]]; then
      ADAPTER_PATH="${LORA_OUTPUT_DIR}"
    fi
  fi
  TASK_ARGS=()
fi

if [[ -n "$PROMPT_KEY" ]]; then
  instruction=$(python3 part3/utils2/prompt_catalog.py "$PROMPT_KEY" "${TASK_ARGS[@]}") || exit 1
  TASK_ARGS+=(--instruction "$instruction")
  PRED_DIR="${PRED_DIR}/by-prompt/${PROMPT_KEY}"
fi

if [[ "$NUM_EXAMPLES_PER_CLASS" != 1 ]]; then
  TASK_ARGS+=(--num_examples_per_class "$NUM_EXAMPLES_PER_CLASS")
  PRED_DIR="${PRED_DIR}/examples-per-class-${NUM_EXAMPLES_PER_CLASS}"
fi

if [[ ! -d "${UTILS_DIR}" ]]; then
  echo "${UTILS_DIR} not found: submit the job from the repository root"; exit 1
fi
echo "Dataset: ${DATASET} | utils: ${UTILS_DIR} | data: ${DATA_DIR} | predictions: ${PRED_DIR}"

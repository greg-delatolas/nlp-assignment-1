#!/bin/bash
# Shared dataset selection, sourced by every part3 job script:
#     source part3/dataset_config.sh "$@"
# Run job scripts from the repository root:
#     sbatch part3/<script>.sh              # AG News  (tutorial): part3/utils,  part3/data
#     sbatch part3/<script>.sh --emotions   # emotion  (project):  part3/utils2, part3/data/emotion
#     sbatch part3/generate-few-shot.sh --emotions --model_name google/gemma-3-1b-it
#     sbatch part3/generate-0-shot.sh --emotions --temperature 0.7   # sample instead of greedy decoding
#     sbatch part3/generate-0-shot.sh --emotions --split test        # official emotion test tweets
# Fine-tuning (fine-tuning.sh and generate-ft-*.sh only):
#     --run_name NAME            name of the run; keeps its adapters and predictions apart
#     --split tuning|cv|test     data to use (default: cv). Training accepts tuning and cv
#     --fold N                   train or evaluate one fold only
# OOD scripts only:
#     --normalised_ood           use ood_set_normalised.pkl (results go to ood_normalised/)
#     --typos 10|20|40           use test_typos_<N>.pkl, the test set with typos (results go to typos_<N>/)
#   Training settings, which need --run_name and which evaluation ignores:
#     --learning_rate X  --lora_r N  --lora_targets attention|attention-mlp  --num_train_epochs N
#     --train_batch_size N  --train_seed N  --max_steps N  --gradient_checkpointing
# Create the datasets first with: python part3/create_datasets.py [--emotions]

PROMPT_KEY=""
ANSWER_FORMAT=letter
NUM_EXAMPLES_PER_CLASS="${DEFAULT_EXAMPLES_PER_CLASS:-0}"
TEMPERATURE=""   # empty = greedy decoding
CLASSIFICATION_FLAGS=false
EMOTIONS=false
RUN_NAME=""
SPLIT=cv
FOLD=""
FT_FLAGS=false      # --run_name, --split, --fold or a training setting was given
TRAIN_FLAGS=false   # a training setting was given
TRAIN_BATCH_SIZE=64
TRAIN_ARGS=()
OOD_FILE=ood_set.pkl
OOD_SPLIT=ood
requested_adapter_path="${ADAPTER_PATH:-}"
while (( $# )); do
  case "$1" in
    --emotions)
      EMOTIONS=true
      shift
      ;;
    --prompt)
      CLASSIFICATION_FLAGS=true
      if [[ -z "${2:-}" || "$2" == --* ]]; then
        echo "--prompt requires a key from part3/prompts.json" >&2
        exit 1
      fi
      PROMPT_KEY="$2"
      shift 2
      ;;
    --num_examples_per_class)
      CLASSIFICATION_FLAGS=true
      if [[ ! "${2:-}" =~ ^(0|[1-9][0-9]*)$ ]]; then
        echo "--num_examples_per_class requires a nonnegative integer" >&2
        exit 1
      fi
      NUM_EXAMPLES_PER_CLASS="$2"
      shift 2
      ;;
    --answer_format)
      CLASSIFICATION_FLAGS=true
      case "${2:-}" in
        letter|class_name) ANSWER_FORMAT="$2" ;;
        *) echo "--answer_format expects letter or class_name" >&2; exit 1 ;;
      esac
      shift 2
      ;;
    --temperature)
      CLASSIFICATION_FLAGS=true
      if [[ ! "${2:-}" =~ ^[0-9]+([.][0-9]+)?$ || ! "${2:-}" =~ [1-9] ]]; then
        echo "--temperature requires a positive number, e.g. 0.7 (omit it for greedy decoding)" >&2
        exit 1
      fi
      TEMPERATURE="$2"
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
    --run_name)
      if [[ ! "${2:-}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
        echo "--run_name may only contain letters, numbers, dots, underscores and hyphens" >&2
        exit 1
      fi
      FT_FLAGS=true
      RUN_NAME="$2"
      shift 2
      ;;
    --split)
      case "${2:-}" in
        tuning|cv|test) SPLIT="$2" ;;
        *) echo "--split expects tuning, cv or test" >&2; exit 1 ;;
      esac
      if [[ "${ID_GENERATION:-false}" == true ]]; then
        if [[ "$SPLIT" == tuning ]]; then
          echo "generate-0-shot.sh accepts --split cv or test" >&2
          exit 1
        fi
      else
        FT_FLAGS=true
      fi
      shift 2
      ;;
    --fold)
      if [[ ! "${2:-}" =~ ^[0-4]$ ]]; then
        echo "--fold expects a number from 0 to 4" >&2
        exit 1
      fi
      FT_FLAGS=true
      FOLD="$2"
      shift 2
      ;;
    --learning_rate)
      if [[ ! "${2:-}" =~ ^([0-9]+([.][0-9]+)?|[.][0-9]+)([eE]-?[0-9]+)?$ ]]; then
        echo "--learning_rate requires a positive number, e.g. 1e-4" >&2
        exit 1
      fi
      TRAIN_FLAGS=true
      TRAIN_ARGS+=("$1" "$2")
      shift 2
      ;;
    --lora_r|--num_train_epochs|--train_batch_size|--max_steps)
      if [[ ! "${2:-}" =~ ^[1-9][0-9]*$ ]]; then
        echo "$1 requires a positive integer" >&2
        exit 1
      fi
      TRAIN_FLAGS=true
      case "$1" in
        --lora_r) TRAIN_ARGS+=(--r "$2") ;;   # fine_tuning.py sets alpha to 2r
        --train_batch_size) TRAIN_BATCH_SIZE="$2" ;;
        # A short profiling run also counts the FLOPs that full fine-tuning would need
        --max_steps) TRAIN_ARGS+=(--max_steps "$2" --compare_full_flops) ;;
        *) TRAIN_ARGS+=("$1" "$2") ;;
      esac
      shift 2
      ;;
    --train_seed)
      if [[ ! "${2:-}" =~ ^[0-9]+$ ]]; then
        echo "--train_seed requires a nonnegative integer" >&2
        exit 1
      fi
      TRAIN_FLAGS=true
      TRAIN_ARGS+=("$1" "$2")
      shift 2
      ;;
    --lora_targets)
      case "${2:-}" in
        attention) ;;   # the default in fine_tuning.py
        attention-mlp) TRAIN_ARGS+=(--target_modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj) ;;
        *) echo "--lora_targets expects attention or attention-mlp" >&2; exit 1 ;;
      esac
      TRAIN_FLAGS=true
      shift 2
      ;;
    --normalised_ood)
      if [[ "${OOD_SCRIPT:-false}" != true ]]; then
        echo "--normalised_ood only works with the OOD scripts" >&2
        exit 1
      fi
      OOD_FILE=ood_set_normalised.pkl
      OOD_SPLIT=ood_normalised
      shift
      ;;
    --typos)
      if [[ "${OOD_SCRIPT:-false}" != true ]]; then
        echo "--typos only works with the OOD scripts" >&2
        exit 1
      fi
      case "${2:-}" in
        10|20|40) ;;
        *) echo "--typos expects 10, 20 or 40" >&2; exit 1 ;;
      esac
      OOD_FILE="test_typos_$2.pkl"
      OOD_SPLIT="typos_$2"
      shift 2
      ;;
    --gradient_checkpointing)
      TRAIN_FLAGS=true
      TRAIN_ARGS+=("$1")
      shift
      ;;
    *) echo "Unknown argument '$1'" >&2; exit 1 ;;
  esac
done

if [[ "${PARAPHRASE_ONLY:-false}" == true && "$CLASSIFICATION_FLAGS" == true ]]; then
  echo "Pass classification options to generate-0-shot-paraphrases.sh after paraphrase.sh creates the texts." >&2
  exit 1
fi

if [[ "$FT_FLAGS" == true || "$TRAIN_FLAGS" == true ]]; then
  if [[ "${TRAINING_ONLY:-false}" != true && "${USES_ADAPTER:-false}" != true ]]; then
    echo "Run names, splits, folds and training settings only work with fine-tuning.sh and generate-ft-*.sh" >&2
    exit 1
  fi
  if [[ -z "$RUN_NAME" && ( "$TRAIN_FLAGS" == true || "$SPLIT" == tuning ) ]]; then
    echo "Training settings and --split tuning require --run_name, so that runs do not overwrite each other" >&2
    exit 1
  fi
  if [[ "${TRAINING_ONLY:-false}" == true && "$SPLIT" == test ]]; then
    echo "Training only accepts --split tuning or --split cv" >&2
    exit 1
  fi
  if [[ "$SPLIT" == tuning && "${FOLD:-0}" != 0 ]]; then
    echo "The tuning split only has fold 0" >&2
    exit 1
  fi
fi

if [[ "${EMOTIONS}" == true ]]; then
  DATASET="emotion"
  UTILS_DIR="part3/utils2"
  DATA_DIR="part3/data/emotion"
  LORA_OUTPUT_DIR="part3/lora-models/emotion"   # where fine-tuning saves adapters
  ADAPTER_PATH="${LORA_OUTPUT_DIR}"              # where ft generation loads them from
  # Extra arguments only utils2 understands (label ids 0..5 in this order)
  TASK_ARGS=(--class_names sadness joy love anger fear surprise
             --task_description "You are a bot that predicts the emotion expressed in a text.")
else
  DATASET="ag_news"
  UTILS_DIR="part3/utils"
  DATA_DIR="part3/data"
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

if [[ "$ANSWER_FORMAT" == class_name ]]; then
  UTILS_DIR="part3/utils2"
  TASK_ARGS+=(--answer_format class_name)
fi

variant=""
if [[ -n "$PROMPT_KEY" ]]; then
  instruction=$(python3 part3/utils2/prompt_catalog.py "$PROMPT_KEY" "${TASK_ARGS[@]}") || exit 1
  TASK_ARGS+=(--instruction "$instruction")
  variant="/by-prompt/${PROMPT_KEY}"
fi

if [[ "$ANSWER_FORMAT" == class_name ]]; then
  variant="${variant}/class_name"
fi

LORA_OUTPUT_DIR="${LORA_OUTPUT_DIR}${variant}"
INSTRUCTION_TYPE=0-shot
if [[ "$NUM_EXAMPLES_PER_CLASS" != 0 ]]; then
  INSTRUCTION_TYPE=few-shot
  TASK_ARGS+=(--num_examples_per_class "$NUM_EXAMPLES_PER_CLASS")
  LORA_OUTPUT_DIR="${LORA_OUTPUT_DIR}/examples-per-class-${NUM_EXAMPLES_PER_CLASS}"
fi
# Tuning and CV adapters of a run stay apart: they were trained on different data.
# The test and OOD sets are evaluated with the CV adapters.
if [[ -n "$RUN_NAME" ]]; then
  adapter_split=cv
  if [[ "$SPLIT" == tuning ]]; then adapter_split=tuning; fi
  LORA_OUTPUT_DIR="${LORA_OUTPUT_DIR}/runs/${RUN_NAME}/${adapter_split}"
fi
if [[ "$FT_FLAGS" == true || "$TRAIN_FLAGS" == true ]]; then
  UTILS_DIR="part3/utils2"
fi
# A customized training run and its evaluation use the same adapter directory.
if [[ -n "$RUN_NAME" || -n "$variant" || "$NUM_EXAMPLES_PER_CLASS" != 0 ]]; then
  ADAPTER_PATH="$LORA_OUTPUT_DIR"
fi
ADAPTER_PATH="${requested_adapter_path:-$ADAPTER_PATH}"

# Temperature only affects generation. Fine-tuning accepts the flag, so both jobs can share
# the same options, but ignores it: the trained adapter does not depend on it.
if [[ -n "$TEMPERATURE" ]]; then
  if [[ "${TRAINING_ONLY:-false}" == true ]]; then
    echo "Note: --temperature does not affect fine-tuning and is ignored."
  else
    UTILS_DIR="part3/utils2"
    TASK_ARGS+=(--temperature "$TEMPERATURE")
  fi
fi

if [[ ! -d "${UTILS_DIR}" ]]; then
  echo "${UTILS_DIR} not found: submit the job from the repository root"; exit 1
fi
prediction_directory() {
  python3 part3/utils2/model_names.py "$MODEL_NAME" "$INSTRUCTION_TYPE" \
    --dataset "$DATASET" --answer_format "$ANSWER_FORMAT" --prompt "$PROMPT_KEY" \
    --num_examples_per_class "$NUM_EXAMPLES_PER_CLASS" \
    ${TEMPERATURE:+--temperature "$TEMPERATURE"} ${RUN_NAME:+--run_name "$RUN_NAME"} "$@"
}

echo "Dataset: ${DATASET} | utils: ${UTILS_DIR} | data: ${DATA_DIR}"

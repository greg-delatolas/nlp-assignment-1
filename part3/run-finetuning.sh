#!/bin/bash
# Submit the whole Qwen2.5-0.5B LoRA pipeline. Run it on the login node:
#     bash part3/run-finetuning.sh            # profile -> tune -> 5-fold CV -> test and OOD
#     bash part3/run-finetuning.sh --seeds    # also train fold 0 with two more seeds
# Each job chooses its settings from earlier results (see finetune_step.py). If a job fails, the jobs
# that need it are cancelled. Fix the problem and run this script again: finished runs are skipped.

cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

SEEDS=false
case "${1:-}" in
  "") ;;
  --seeds) SEEDS=true ;;
  *) echo "Usage: bash part3/run-finetuning.sh [--seeds]" >&2; exit 1 ;;
esac

# Find problems before submitting anything
for name in cross_validation_sets tuning_set test_set ood_set; do
  if [[ ! -f "part3/data/emotion/${name}.pkl" ]]; then
    echo "part3/data/emotion/${name}.pkl not found. See Setup in part3/notes.md" >&2
    exit 1
  fi
done
if ! .venv/bin/python -c 'import importlib.util, sys; sys.exit(importlib.util.find_spec("trl") is None)'; then
  echo "trl is not installed in .venv: run uv sync" >&2
  exit 1
fi
# Two pipelines at the same time would write to the same folders
queued=$(squeue --me --noheader --format=%j) || { echo "Could not check the queue with squeue" >&2; exit 1; }
if grep -q '^ft05-' <<< "$queued"; then
  echo "Pipeline jobs are already queued or running. Check them with: squeue --me" >&2
  exit 1
fi

JOBS=()
# submit NAME DEPENDENCIES STEP...   (DEPENDENCIES: job IDs separated by ":", or "" for none)
# Sets JOB to the new job's ID.
submit() {
  local name=$1 after=$2; shift 2
  local options=(--parsable --job-name="ft05-${name}")
  if [[ -n "$after" ]]; then
    options+=(--dependency="afterok:${after}" --kill-on-invalid-dep=yes)
  fi
  if ! JOB=$(sbatch "${options[@]}" part3/finetune-step.sh "$@"); then
    echo "Could not submit ${name}." >&2
    if (( ${#JOBS[@]} )); then
      echo "Cancelling the jobs submitted so far: ${JOBS[*]}" >&2
      scancel "${JOBS[@]}"
    fi
    exit 1
  fi
  JOB=${JOB%%;*}   # --parsable may add ";cluster"
  JOBS+=("$JOB")
  printf '%-10s %-14s %s\n' "$JOB" "$name" "${after:+after ${after}}"
}

# Stage 0. Batch size 64 is only a measurement: nothing waits for it.
submit profile-16 "" profile 16; profile=$JOB
submit profile-64 "" profile 64

# Stage 1
lr_jobs=""
for lr in 5e-5 1e-4 2e-4; do
  submit "lr-${lr}" "$profile" tune-lr "$lr"
  lr_jobs="${lr_jobs:+${lr_jobs}:}${JOB}"
done
submit rank "$lr_jobs" tune-rank; rank=$JOB
submit epochs "$rank" tune-epochs; selected=$JOB

# Stage 2
final_jobs=""
for fold in 0 1 2 3 4; do
  submit "final-${fold}" "$selected" final "$fold"
  final_jobs="${final_jobs:+${final_jobs}:}${JOB}"
done
submit evaluate "$final_jobs" evaluate
if [[ "$SEEDS" == true ]]; then
  for seed in 1 2; do
    submit "seed-${seed}" "$selected" seed "$seed"
  done
fi

echo
echo "Submitted ${#JOBS[@]} jobs. Check them with: squeue --me"
echo "Cancel all of them with: scancel ${JOBS[*]}"
echo "Chosen settings (after the epochs job): part3/lora-models/emotion/selected-settings.json"

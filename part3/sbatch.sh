#!/bin/bash
job_dir=$(dirname "${BASH_SOURCE[0]}")

sbatch "${job_dir}/generate-few-shot.sh" "$@" || exit 1
sbatch "${job_dir}/fine-tuning.sh" "$@"

## Get to Work 1
* Leaderboard on llms on sentiment analysis: https://huggingface.co/spaces/btzsc/btzsc-leaderboard
* Try (2) different prompts and compare.
* Try different combination of top_p and temperature, as well as greedy generation.
* Try also different family of llms (We could try also Jev model)

## Get to Work 2
* LoRA, we could also inspect others as well.
* Performance per flop (?)

## Get to Work 3
* Compare with Jev or another family
* Rope for the chosen model family
* Compare with projects 1,2
* Pareto curve check the [medium link](https://cobusgreyling.medium.com/the-pareto-frontier-for-ai-agents-fa477eaaac6e)

## Get to Work 4
* Go Emotions dataset [hugging face](https://huggingface.co/datasets/google-research-datasets/go_emotions)
* Check tutorial for paraphrastic variation
* Not sure about the last bullet.


## Get to Work 5
* Uncertainty quantification error (Conformal prediction).
* Ensemble of models.
* User feedback + investigate at which prompts the model fails.

## Extra mile
* Write the prompt 2 times.
* Chain of thought.

## Running jobs

Run everything from the repository root on the cluster, in Bash. Follow a job with `tail -n 60 -F slurm-<job id>.out`.

### Options

| Option | Meaning |
| --- | --- |
| `--emotions` | Emotion dataset (default: AG News). |
| `--model_name MODEL` | Course alias, Hugging Face ID or local checkpoint. |
| `--prompt KEY` | Prompt from [prompts.json](prompts.json). |
| `--answer_format letter\|class_name` | Default `letter`. |
| `--num_examples_per_class N` | `0` = zero-shot. Default `1` for `generate-few-shot*`, otherwise `0`. |
| `--temperature T` | Sample at temperature `T` (default: greedy). Ignored by fine-tuning. |

`paraphrase.sh` only accepts `--emotions` and `--model_name`. For OpenJev, see [Model comparison](#model-comparison-0-shot).

### Results

Predictions: `part3/predictions/<0-shot|few-shot>/<abc|class_names>/<model>/<emotions|ag_news>/`, followed by these folders when they apply:

`by-prompt/<key>/`, `examples-per-class-N/` (N > 1), `temperature-T/`, `run-<name>/`, then `ood/`, `paraphrases/`, `tuning/` or `test/`

* There is one JSON file per fold. Inference cost is saved next to it in `cost_*.json`.
* Runs with the same path overwrite each other. Use a new prompt key when you edit a prompt. An `ADAPTER_PATH` or `INPUT_PARAPHRASED_PATH` override does not change the path.
* Invalid answers are retried up to 3 times, then count as wrong.
* Few-shot runs (N > 0) use `instruction_type="few-shot"`, even if the script name contains `0-shot`. Fine-tuned runs need `use_adapter=True`.

```python
from part3.utils2.eval_analysis_utils import evaluate_predictions

evaluate_predictions(
    output_path="part3/predictions/0-shot/class_names/qwen-0.5b-instruct/emotions/by-prompt/prompt1",
    model_name="qwen-0.5b-instruct",
    instruction_type="0-shot",
    labels=list(range(6)),
)
```


## Get to Work 1: prompting

### Answer format

```bash
sbatch part3/generate-0-shot.sh --emotions --model_name qwen-0.5b-instruct --answer_format class_name
sbatch part3/generate-0-shot.sh --emotions --model_name qwen-0.5b-instruct
sbatch part3/generate-0-shot.sh --emotions --model_name Qwen/Qwen3-4B --answer_format class_name
sbatch part3/generate-0-shot.sh --emotions --model_name Qwen/Qwen3-4B
```

### Prompts

```bash
for prompt in prompt1 prompt2 prompt3 prompt4; do
  sbatch part3/generate-0-shot.sh --emotions --model_name Qwen/Qwen3-4B --answer_format class_name --prompt "$prompt"
done
```

### Number of examples

```bash
for model in Qwen/Qwen3-4B qwen-0.5b-instruct; do
  for n in 1 2 4 8; do
    sbatch part3/generate-few-shot.sh --emotions --model_name "$model" --answer_format class_name --prompt prompt1 --num_examples_per_class "$n"
  done
done
```

### Temperature

Greedy is the baseline: **do not rerun it**. The notebook uses the saved `prompt1` run, or the default-prompt run if there is none (same text). Sampling uses `top_p=1`, `top_k=0` and seed 0.

```bash
for t in 0.3 0.7 1.0 1.5; do
  sbatch part3/generate-0-shot.sh --emotions --model_name Qwen/Qwen3-4B --answer_format class_name --prompt prompt1 --temperature "$t"
done
```

* `first_pass_label`: answer before retries (`-1` = invalid). Shows the direct effect of temperature.
* `predicted_label`: final answer. Use it to compare with greedy.
* Retries use the run's temperature; greedy runs retry at 1.0.
* The saved greedy runs have no first-pass labels, so first-pass rates are compared with T=0.3.

Invalid-answer counts: `grep -E "temperature .*batch size|unparseable" slurm-*.out`

### Model comparison (0-shot)

Qwen3-4B (`prompt1`, class names) is already done: **do not rerun it**.

```bash
# Gemma 4 E4B: same settings as Qwen. Downloads about 16 GB the first time.
sbatch --time=01:00:00 part3/generate-0-shot.sh --emotions --model_name google/gemma-4-E4B-it --answer_format class_name --prompt prompt1

# OpenJev 4B: about 9 GB
sbatch part3/openjev-0-shot.sh --emotions
```

OpenJev scores one hypothesis per emotion and picks the one with the highest entailment probability:

* It only accepts `--emotions` and `--model_name`. There is no prompt, sampling or invalid answer.
* It uses the authors' template, not tuned on our data, and a pinned version of the weights.
* The log should show `Sanity check, P(entailment): <high>, <low>`. If the check fails, the job stops without saving predictions.

The notebook reads these folders in `part3/predictions/0-shot/class_names/`:

* `Qwen%2FQwen3-4B/emotions/by-prompt/prompt1/`
* `google%2Fgemma-4-E4B-it/emotions/by-prompt/prompt1/`
* `AlexWortega%2Fopenjev%2Fqwen3.5-4b-nli-v5/emotions/`


## Get to Work 2 and 3: fine-tuning

**Qwen2.5-0.5B only** (`qwen-0.5b-instruct`). LoRA on the attention layers (Q/K/V/O), `prompt1`, class names, no demonstrations, batch size 16. The loss only covers the answer, so do not compare with adapters trained before this change.

| Data | Use |
| --- | --- |
| `tuning` (80/20 split of fold 0's training texts) | Choose settings |
| `cv` | Final comparison |
| test set | Once, at the end |
| OOD | Final robustness check |
| devtest | Error analysis only |

**Overlap:** the tuning texts are also validation texts in folds 1–4, so CV scores may be slightly optimistic. Fold 0's validation texts and the test set are not used for tuning. No final adapter trains on its own validation texts.

### Options

Only for `fine-tuning.sh` and `generate-ft-*.sh`:

| Option | Meaning |
| --- | --- |
| `--run_name NAME` | Keeps runs apart. Training does not overwrite an existing adapter. |
| `--split tuning\|cv\|test` | Default `cv`. `test` is for evaluation only and uses the CV adapters. Not for OOD. |
| `--fold N` | One fold only (0 to 4). |

Training settings. They need `--run_name`, as does `--split tuning`. Evaluation ignores them.

| Option | Default |
| --- | --- |
| `--learning_rate X` | `2e-4` |
| `--lora_r N` (alpha is always `2r`) | `8` |
| `--lora_targets attention\|attention-mlp` | `attention` |
| `--num_train_epochs N` | `1` |
| `--train_batch_size N` | `64` (the commands below use 16) |
| `--train_seed N` | `0` |
| `--max_steps N` (short profiling run, also compares FLOPs with full fine-tuning) | off |
| `--gradient_checkpointing` (less memory, more FLOPs) | off |

### Setup (once)

```bash
uv sync
source .venv/bin/activate
python part3/create_datasets.py --emotions --tuning_split   # only writes tuning_set.pkl
uv pip install nvidia-ml-py   # optional, records GPU energy; reinstall after each uv sync
```

### Run everything automatically

After Setup, on the login node:

```bash
bash part3/run-finetuning.sh           # add --seeds for the optional seed runs (2c)
```

It submits all the jobs. Each one waits for the jobs it needs and picks its settings when it starts. Do not submit the manual commands below at the same time.

| Jobs | What they do |
| --- | --- |
| `profile-16` | 50 training steps, predictions and a check of the FLOP ratios. Everything except `profile-64` waits for it. |
| `profile-64` | Measurement only. It may run out of memory; nothing waits for it. |
| `lr-*` | 3 learning rates. The highest tuning macro-F1 wins. |
| `rank` | r=32. Must beat r=8 by more than 0.005, otherwise r=8. |
| `epochs` | 3 epochs. Must beat 1 epoch by more than 0.005, otherwise 1. Saves the chosen settings. |
| `final-0` to `final-4` | Train the 5 CV folds |
| `evaluate` | CV, test and OOD predictions with all 5 adapters |
| `seed-1`, `seed-2` | Only with `--seeds` |

* The batch size is always 16.
* Chosen settings and tuning scores: `part3/lora-models/emotion/selected-settings.json`
* Progress: `squeue --me`
* If a job fails, the jobs that need it are cancelled. Fix the problem, wait until no `ft05-` jobs are left, and run the script again. Finished runs are skipped. If their settings differ, the job stops.
* The settings are in `finetune_step.py`. Learning rates are also listed in `run-finetuning.sh`.
* Not included: the OOD zero-shot baseline (see Get to Work 4).

The Helpers, Stage 1 and Stage 2 commands below are the manual version.

### Helpers (run in every new terminal)

Also set any of `LR`, `R` and `EPOCHS` that you have already chosen.

```bash
BS=16
model=(--emotions --model_name qwen-0.5b-instruct --prompt prompt1 --answer_format class_name)

# tune RUN_NAME TRAINING_OPTIONS...: train on the tuning split, then predict
tune() {
  local name=$1 job; shift
  job=$(sbatch --parsable part3/fine-tuning.sh "${model[@]}" --split tuning --run_name "$name" "$@") || return
  sbatch --dependency="afterok:${job}" part3/generate-ft-0-shot.sh "${model[@]}" --split tuning --run_name "$name"
}

# final: train the 5 CV folds with LR, R and EPOCHS, then predict
final() {
  local jobs="" job fold
  for fold in 0 1 2 3 4; do
    job=$(sbatch --parsable part3/fine-tuning.sh "${model[@]}" --run_name final --split cv --fold "$fold" \
      --train_batch_size "$BS" --learning_rate "$LR" --lora_r "$R" --num_train_epochs "$EPOCHS") || return
    jobs="${jobs}:${job}"
  done
  sbatch --dependency="afterok${jobs}" part3/generate-ft-0-shot.sh "${model[@]}" --run_name final
}
```

### Stage 0: check that it runs and what it costs

Ignore F1. In `cost.json`, check for no `flops_error`, `lora_vs_forward` ≈ 2 and `full_vs_forward` ≈ 3.

```bash
tune profile-bs16 --train_batch_size 16 --max_steps 50
sbatch part3/fine-tuning.sh "${model[@]}" --split tuning --run_name profile-bs64 --train_batch_size 64 --max_steps 50
```

Use batch size 16 unless 64 is much faster. If you change it, set `BS` before Stage 1 and keep it fixed.

**Why not 4B?** Cost. Its accuracy after fine-tuning was not tested. 4B profile (A100 40 GB, 50 steps, do not rerun):

| | Result |
| --- | --- |
| Batch size 16 | 40.1 examples/s, 19.0 GiB peak allocated (28.2 reserved), 240 W |
| Batch size 64 | Out of memory |
| FLOPs vs a forward pass | LoRA 2.01×, full fine-tuning 3.01× |
| Generation | About 125 texts/s, 0/2784 invalid |

### Stage 1: choose settings

Choose by tuning macro-F1. If practically tied, choose the cheaper run. Run the steps in order; jobs within a step run in parallel. The values marked "replace" are placeholders.

**1a. Learning rate**

```bash
for lr in 5e-5 1e-4 2e-4; do
  tune "r8-lr${lr}-attn-ep1" --train_batch_size "$BS" --learning_rate "$lr"
done
```

**1b. Rank:** 32 vs 8 (from 1a)

```bash
LR=1e-4   # replace: best from 1a
tune "r32-lr${LR}-attn-ep1" --train_batch_size "$BS" --learning_rate "$LR" --lora_r 32
```

**1c. Epochs:** 3 vs 1 (best run so far)

```bash
R=8   # replace: best from 1b
tune "r${R}-lr${LR}-attn-ep3" --train_batch_size "$BS" --learning_rate "$LR" --lora_r "$R" --num_train_epochs 3
```

**Score a run:** change `run`

```python
from part3.utils2.eval_analysis_utils import evaluate_predictions
from part3.utils2.model_names import prediction_directory

model, run = "qwen-0.5b-instruct", "r8-lr1e-4-attn-ep1"
path = prediction_directory("part3/predictions", model, "0-shot", dataset="emotion", answer_format="class_name",
                            prompt="prompt1", split="tuning", use_adapter=True, run_name=run)
evaluate_predictions(path, model, "0-shot", labels=list(range(6)), use_adapter=True)
```

For the final CV scores, use `run="final"` and `split=""`.

### Stage 2: final results

Do not change settings based on these results.

**2a. 5-fold CV**

```bash
EPOCHS=1   # replace: best from 1c
final
```

**2b. Test (once) and OOD** (after 2a finishes). Each job runs all 5 adapters.

```bash
sbatch part3/generate-ft-0-shot.sh "${model[@]}" --run_name final --split test
sbatch part3/generate-ft-0-shot-ood.sh "${model[@]}" --run_name final
```

**2c. Optional: training randomness.** Fold 0 with two more seeds. Compare with fold 0 of `final` (seed 0). Report the spread separately: do not add these scores to the 5 CV folds.

```bash
for seed in 1 2; do
  job=$(sbatch --parsable part3/fine-tuning.sh "${model[@]}" --run_name "final-seed${seed}" --split cv --fold 0 \
    --train_batch_size "$BS" --learning_rate "$LR" --lora_r "$R" --num_train_epochs "$EPOCHS" --train_seed "$seed") &&
  sbatch --dependency="afterok:${job}" part3/generate-ft-0-shot.sh "${model[@]}" --run_name "final-seed${seed}" --fold 0
done
```

**2d. Compare**

* CV macro-F1 with ROPE (correlated t-test): 0.5B zero-shot, few-shot and LoRA. Also show fold 0 separately. Show all few-shot counts.
* Extra reference: 4B zero-shot (different model and method)
* Test macro-F1 against Projects 1 and 2
* Paired bootstrap on the test set, where both models have saved predictions: use the same resampled texts for both and take the macro-F1 difference (about 10,000 resamples, 95% interval). For LoRA, average the F1 of the 5 adapters in each resample. This measures uncertainty from the test texts, not from training.
* OOD macro-F1: LoRA vs 0.5B zero-shot
* Pareto plots: macro-F1 against training GPU-hours and inference time

### Training files

`part3/lora-models/emotion/by-prompt/prompt1/class_name/runs/<run name>/<tuning|cv>/<model>-fold-<N>/` contains:

* `lora-adapter/`
* `cost.json`: excludes loading, evaluation and FLOP counting. FLOPs are estimated from 4 batches.
* `trainer_log_history.json`: losses
* `meta_data.json`: settings

In `test/` and `ood/`, the number in a prediction file name is the adapter's fold. Inference cost includes retries but not loading.

### Other fine-tuning runs

Runs without a name can also use other prompts or demonstrations. Use the same options for training and evaluation. Demonstrations come from the fold's training data and are not used as training targets. To use an adapter with other prompt settings, set `ADAPTER_PATH` to the folder that contains its `<model>-fold-<N>` folders.

```bash
options=(--emotions --model_name qwen-0.5b-instruct --prompt prompt2 --answer_format class_name --num_examples_per_class 2)
job_id=$(sbatch --parsable part3/fine-tuning.sh "${options[@]}")
sbatch --dependency="afterok:${job_id}" part3/generate-ft-0-shot.sh "${options[@]}"
sbatch --dependency="afterok:${job_id}" part3/generate-ft-0-shot-ood.sh "${options[@]}"   # fold 0 adapter only

# Few-shot generation and fine-tuning with the same options
bash part3/sbatch.sh --emotions --prompt prompt2 --answer_format class_name --num_examples_per_class 2
```


## Get to Work 4: robustness

### OOD (GoEmotions)

Fine-tuned model: see 2b. Zero-shot uses `generate-0-shot-ood.sh` (10-minute default limit). It writes to the same folder as `generate-few-shot-ood.sh` with `--num_examples_per_class 0`, so run only one of the two.

```bash
# 0.5B zero-shot: baseline for the fine-tuned model
sbatch part3/generate-0-shot-ood.sh --emotions --model_name qwen-0.5b-instruct --prompt prompt1 --answer_format class_name

# Optional: 4B zero-shot as an extra reference
sbatch --time=00:30:00 part3/generate-0-shot-ood.sh --emotions --model_name Qwen/Qwen3-4B --prompt prompt1 --answer_format class_name

# Few-shot example
sbatch part3/generate-few-shot-ood.sh --emotions --prompt prompt2 --answer_format class_name --num_examples_per_class 2
```

### Earlier models (Projects 1 and 2) on OOD

Best Project 1 model (`indicator__logistic`, majority vote of 5 folds) and Project 2 model (`lstm_bi_l2`, 9 models) on the test set and on the raw and normalised OOD texts. Analysis: the domain-shift section of `project.ipynb`.

```bash
# 1. Normalised OOD texts (lowercase, no punctuation or [NAME]), once, on the cluster
python part3/create_datasets.py --emotions --normalised_ood

# 2. Submit from the repository root with part1/results, part2/results and the GloVe Twitter 50d file accessible to the job.
sbatch part3/earlier-models.sh

# 3. Qwen zero-shot on the official Twitter test split and LLMs on normalised OOD texts
sbatch part3/generate-0-shot.sh --emotions --model_name qwen-0.5b-instruct --prompt prompt1 --answer_format class_name --split test
sbatch part3/generate-ft-0-shot-ood.sh --emotions --model_name qwen-0.5b-instruct --prompt prompt1 --answer_format class_name --run_name final --normalised_ood
sbatch part3/generate-0-shot-ood.sh --emotions --model_name qwen-0.5b-instruct --prompt prompt1 --answer_format class_name --normalised_ood
sbatch --time=00:30:00 part3/generate-0-shot-ood.sh --emotions --model_name Qwen/Qwen3-4B --prompt prompt1 --answer_format class_name --normalised_ood   # optional
```

* `earlier_models.py` rebuilds the Project 1 tokenizer and the Project 2 vocabulary, then checks every model against its saved test score (0.8095 for Project 1, `part2/results/tables/best_lstm_test_scores.csv` for Project 2). If a score does not match, nothing is saved. Options: `--part1_results`, `--part2_dir`, `--part2_scores`, `--glove`, `--only project1|project2`.
* `--normalised_ood` works with the three OOD scripts and writes to `ood_normalised/`, so raw OOD results are kept.

### Paraphrases

600 texts (100 per emotion) from fold 0's validation texts, one DIPPER paraphrase each. The fine-tuned model uses the fold 0 adapter, which was not trained on them. Predictions for the original texts come from the saved fold 0 CV runs. Analysis: the paraphrase section of `project.ipynb`.

```bash
# 1. Create the paraphrases (DIPPER uses your Hugging Face cache; HF_HOME can point to a writable cache)
job_id=$(sbatch --parsable part3/paraphrase.sh --emotions)

# 2. Classify them (after step 1)
dep=--dependency="afterok:${job_id}"
sbatch "$dep" part3/generate-0-shot-paraphrases.sh --emotions --model_name qwen-0.5b-instruct --prompt prompt1 --answer_format class_name
sbatch "$dep" part3/generate-0-shot-paraphrases.sh --emotions --model_name qwen-0.5b-instruct --prompt prompt1 --answer_format class_name --num_examples_per_class 8
sbatch "$dep" part3/generate-ft-0-shot-paraphrases.sh --emotions --model_name qwen-0.5b-instruct --prompt prompt1 --answer_format class_name --run_name final
sbatch "$dep" part3/generate-0-shot-paraphrases.sh --emotions --model_name Qwen/Qwen3-4B --prompt prompt1 --answer_format class_name   # optional
```

`generate-ft-0-shot-paraphrases.sh` only takes `--run_name` (no `--split`, only `--fold 0`) and no demonstrations: the adapter was trained without them.

**Human check** (after running the notebook's paraphrase cells once):

1. The notebook creates `part3/annotations/paraphrase_practice.csv`, `paraphrase_check_A.csv` and `paraphrase_check_B.csv`. Existing files are never overwritten.
2. Both annotators fill in the practice file, compare answers and agree on the rules (see the notebook).
3. Each annotator fills in their own check file (60 pairs) without discussing it: `same_emotion` = yes / no / unsure, `fluent` = yes / no, `comment` optional.
4. Commit the filled files and rerun the notebook cells: agreement, kappa, share of valid pairs and results for the valid pairs.

### Typos

The 2,000 test tweets with a typo in about 10%, 20% and 40% of the words of 3+ letters (swap, delete, neighbouring key, inserted key; never the first letter). Same labels; the typos of a lower rate are kept at higher rates. Clean predictions come from the test runs (`--split test` above and the final LoRA test runs). Analysis: the typo section of `project.ipynb`.

```bash
# 1. Typo texts, once: part3/data/emotion/test_typos_{10,20,40}.pkl
python part3/create_datasets.py --emotions --typos

# 2. Projects 1 and 2 (predicts every split again, including typos_*)
sbatch part3/earlier-models.sh

# 3. 0.5B zero-shot and LoRA (5 adapters) at each rate
for rate in 10 20 40; do
  sbatch --time=00:20:00 part3/generate-0-shot-ood.sh --emotions --model_name qwen-0.5b-instruct --prompt prompt1 --answer_format class_name --typos $rate
  sbatch part3/generate-ft-0-shot-ood.sh --emotions --model_name qwen-0.5b-instruct --prompt prompt1 --answer_format class_name --run_name final --typos $rate
done
```

`--typos 10|20|40` works with the three OOD scripts and writes to `typos_<N>/`.

### Still to do

* Time the zero-shot, few-shot and Project 1 and 2 models for the Pareto plots
* Paraphrases: run the commands above, do the human check, write the interpretation
* Typos: run the commands above, write the interpretation
* Earlier models on OOD: run the commands above, then write what LLMs do that the earlier models probably could not
* Get to Work 5: choose one idea and explain why it should work

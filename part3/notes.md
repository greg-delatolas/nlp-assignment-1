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


## How to call the .sh files

Run these commands from the repository root on the cluster.

All classification jobs and `fine-tuning.sh` accept the same options.

| Option | What it controls |
| --- | --- |
| `--emotions` | Use the emotion dataset. The default dataset is AG News. |
| `--model_name MODEL` | Choose the model by course alias, Hugging Face ID, or local checkpoint. |
| `--prompt KEY` | Load a template such as `prompt1` or `prompt2` from [prompts.json](prompts.json). |
| `--answer_format letter\|class_name` | Choose the answer used for demonstrations, training targets, and scoring. The default is `letter`. |
| `--num_examples_per_class N` | Use `0` for zero-shot or a positive number for distinct demonstrations per class. The two `generate-few-shot*` scripts default to `1`. Other classifiers and fine-tuning default to `0`. |
| `--temperature T` | Sample answers at temperature `T` (a positive number). Omit it for greedy decoding. Fine-tuning accepts the flag but ignores it. `paraphrase.sh` rejects it, as it does the other classification options. |

### Zero-shot emotion classification

Use `--answer_format class_name` to ask the model to reply with one of the six emotion names.

```bash
sbatch part3/generate-0-shot.sh --emotions --prompt prompt1 --answer_format class_name
```

For a tweet labeled `love`, the replies `love` and `Love` both score as correct. A reply of `joy` scores as incorrect. A letter such as `C` triggers a retry. If all three retries produce invalid replies, the prediction counts as incorrect.

Once the job finishes, evaluate its predictions from a Python session started in the repository root. This example uses the script’s default model.

```python
from part3.utils2.eval_analysis_utils import evaluate_predictions

scores = evaluate_predictions(
    output_path="part3/predictions/0-shot/class_names/qwen-0.5b-instruct/emotions/by-prompt/prompt1",
    model_name="qwen-0.5b-instruct",
    instruction_type="0-shot",
    labels=list(range(6)),
)
```

To run the same prompt in the default letter format, omit `--answer_format`.

```bash
sbatch part3/generate-0-shot.sh --emotions --prompt prompt1
```

### Few-shot and out-of-distribution classification

These runs use the same prompt and ask for two distinct examples per emotion (12 demonstrations per input). Each demonstration ends with the emotion name.

```bash
sbatch part3/generate-few-shot.sh --emotions --prompt prompt2 --answer_format class_name --num_examples_per_class 2
sbatch part3/generate-few-shot-ood.sh --emotions --prompt prompt2 --answer_format class_name --num_examples_per_class 2
```

To compare zero-shot on the OOD set, use the same flags with `--num_examples_per_class 0`. With positive counts, use `instruction_type="few-shot"` when evaluating predictions, even when the script name contains `0-shot`.

These commands use the default letter format.

```bash
sbatch part3/generate-few-shot.sh --emotions --prompt prompt1 --num_examples_per_class 3
sbatch part3/generate-few-shot.sh --prompt prompt2 --num_examples_per_class 2
sbatch part3/generate-few-shot-ood.sh --emotions --num_examples_per_class 2
```

### Finding and comparing prediction files

Prediction jobs save one JSON file per fold under `part3/predictions/<0-shot or few-shot>/<abc or class_names>/<model>/<dataset>/`. The job log prints the exact file path. These are the output directories for zero-shot emotion classification with the default prompt.

| Model | Letter answers | Class-name answers |
| --- | --- | --- |
| `qwen-0.5b-instruct` | `0-shot/abc/qwen-0.5b-instruct/emotions/` | `0-shot/class_names/qwen-0.5b-instruct/emotions/` |
| `Qwen/Qwen3-4B` | `0-shot/abc/Qwen%2FQwen3-4B/emotions/` | `0-shot/class_names/Qwen%2FQwen3-4B/emotions/` |

Paths in the table are relative to `part3/predictions/`. The fold filename still includes the model, shot mode, and fold number, e.g. `qwen-0.5b-instruct_0-shot_0.json`.

The dataset folder is `emotions/` for `--emotions` and `ag_news/` for AG News. A named prompt adds `by-prompt/<key>/`, counts above one add `examples-per-class-N/`, and a temperature adds `temperature-T/`. OOD and paraphrase evaluation add `ood/` and `paraphrases/` at the end. Fine-tuned models use their adapter label, e.g. `qwen-0.5b-instruct-ft-lora/`.

For example, an OOD emotion run with Qwen, `prompt2`, class names, and two examples per class writes to `part3/predictions/few-shot/class_names/qwen-0.5b-instruct/emotions/by-prompt/prompt2/examples-per-class-2/ood/`. Pass the directory containing the fold files to `evaluate_predictions`.

Runs that resolve to the same path overwrite the previous JSON for that fold. Use a new prompt key if you edit a template and want to keep both versions. A different script name alone does not create a separate result if both scripts evaluate the same data with the same effective settings. An `ADAPTER_PATH` or `INPUT_PARAPHRASED_PATH` override also reuses the output location for those settings.

### Fine-tuning and evaluation

Train an adapter, then evaluate it with the same dataset, model, prompt, answer format, and count. From Bash, the Slurm dependency runs evaluation after training succeeds.

```bash
options=(--emotions --model_name qwen-0.5b-instruct --prompt prompt2 --answer_format class_name --num_examples_per_class 2)
job_id=$(sbatch --parsable part3/fine-tuning.sh "${options[@]}")
sbatch --dependency="afterok:${job_id}" part3/generate-ft-0-shot.sh "${options[@]}"
sbatch --dependency="afterok:${job_id}" part3/generate-ft-0-shot-ood.sh "${options[@]}"
```

The loss only covers the answer, not the instruction or the input text. Adapters trained before this change used a loss over the whole chat, so do not compare them with new ones.

Fine-tuning reserves the demonstrations from the fold’s training split and trains on the remaining targets. Each evaluation job reads the matching adapter directory. To evaluate an existing adapter with different prompt settings, set `ADAPTER_PATH` to the directory containing its per-fold model directories when submitting the evaluation job. Pass `use_adapter=True` to `evaluate_predictions` for fine-tuned predictions.

### Classifying paraphrases

First create the rewritten texts. Then pass the classification options to the evaluation job. Few-shot demonstrations come from the original training fold.

```bash
job_id=$(sbatch --parsable part3/paraphrase.sh --emotions)
sbatch --dependency="afterok:${job_id}" part3/generate-0-shot-paraphrases.sh --emotions --prompt prompt1 --answer_format class_name --num_examples_per_class 2
```

The `sbatch.sh` helper forwards its arguments to both the few-shot generation job and the fine-tuning job.

```bash
bash part3/sbatch.sh --emotions --prompt prompt2 --answer_format class_name --num_examples_per_class 2
```




### Answer format
sbatch part3/generate-0-shot.sh --emotions --model_name  qwen-0.5b-instruct --answer_format class_name 
sbatch part3/generate-0-shot.sh --emotions --model_name  qwen-0.5b-instruct 
sbatch part3/generate-0-shot.sh --emotions --model_name  Qwen/Qwen3-4B --answer_format class_name 
sbatch part3/generate-0-shot.sh --emotions --model_name  Qwen/Qwen3-4B



### Different prompts
sbatch part3/generate-0-shot.sh --emotions --model_name  Qwen/Qwen3-4B --answer_format class_name --prompt prompt1
sbatch part3/generate-0-shot.sh --emotions --model_name  Qwen/Qwen3-4B --answer_format class_name --prompt prompt2
sbatch part3/generate-0-shot.sh --emotions --model_name  Qwen/Qwen3-4B --answer_format class_name --prompt prompt3
sbatch part3/generate-0-shot.sh --emotions --model_name  Qwen/Qwen3-4B --answer_format class_name --prompt prompt4

### Different number of examples in few-shot

sbatch part3/generate-few-shot.sh --emotions --model_name  Qwen/Qwen3-4B --answer_format class_name --prompt prompt1 --num_examples_per_class 1

sbatch part3/generate-few-shot.sh --emotions --model_name  Qwen/Qwen3-4B --answer_format class_name --prompt prompt1 --num_examples_per_class 2

sbatch part3/generate-few-shot.sh --emotions --model_name  Qwen/Qwen3-4B --answer_format class_name --prompt prompt1 --num_examples_per_class 4

sbatch part3/generate-few-shot.sh --emotions --model_name  Qwen/Qwen3-4B --answer_format class_name --prompt prompt1 --num_examples_per_class 8


#----

sbatch part3/generate-few-shot.sh --emotions --model_name  qwen-0.5b-instruct --answer_format class_name --prompt prompt1 --num_examples_per_class 1

sbatch part3/generate-few-shot.sh --emotions --model_name  qwen-0.5b-instruct --answer_format class_name --prompt prompt1 --num_examples_per_class 2

sbatch part3/generate-few-shot.sh --emotions --model_name  qwen-0.5b-instruct --answer_format class_name --prompt prompt1 --num_examples_per_class 4

sbatch part3/generate-few-shot.sh --emotions --model_name  qwen-0.5b-instruct --answer_format class_name --prompt prompt1 --num_examples_per_class 8


### Temperature (0-shot, class names, prompt1)

Greedy is the baseline. **Do not rerun it.** The notebook reads the saved 0-shot class-name results for each model from the `by-prompt/prompt1/` folder. If there are none, it uses the default-prompt folder, because the prompt text is the same.

Each run below saves its results in `by-prompt/prompt1/temperature-T/`. Only the temperature changes: `top_p=1` and `top_k=0` turn those filters off, and the other model defaults are the same as for greedy. Each temperature is run once, with seed 0.

sbatch part3/generate-0-shot.sh --emotions --model_name Qwen/Qwen3-4B --answer_format class_name --prompt prompt1 --temperature 0.3

sbatch part3/generate-0-shot.sh --emotions --model_name Qwen/Qwen3-4B --answer_format class_name --prompt prompt1 --temperature 0.7

sbatch part3/generate-0-shot.sh --emotions --model_name Qwen/Qwen3-4B --answer_format class_name --prompt prompt1 --temperature 1.0

sbatch part3/generate-0-shot.sh --emotions --model_name Qwen/Qwen3-4B --answer_format class_name --prompt prompt1 --temperature 1.5


#----

sbatch part3/generate-0-shot.sh --emotions --model_name Qwen/Qwen3-4B --answer_format class_name --prompt prompt1 --temperature 0.3

sbatch part3/generate-0-shot.sh --emotions --model_name Qwen/Qwen3-4B --answer_format class_name --prompt prompt1 --temperature 0.7

sbatch part3/generate-0-shot.sh --emotions --model_name Qwen/Qwen3-4B --answer_format class_name --prompt prompt1 --temperature 1.0

sbatch part3/generate-0-shot.sh --emotions --model_name Qwen/Qwen3-4B --answer_format class_name --prompt prompt1 --temperature 1.5


#### Unparseable answers

An unparseable answer is retried up to three times. Temperature runs retry at their own temperature. The saved greedy runs retried by sampling at temperature 1.0. Retries can hide the effect of temperature, so each prediction in the new JSON files stores both results:

* `first_pass_label` is the first answer, before any retries (`-1` = unparseable). It shows the direct effect of temperature.
* `predicted_label` is the final answer after retries. Use it to compare with greedy.

The saved greedy files only have the final answer, so the notebook compares first-pass rates with temperature 0.3 instead. To see the counts in the job logs, run this from the directory where the jobs were submitted:

grep -E "temperature .*batch size|unparseable" slurm-*.out


tail -n 20 -F slurm-{29872894,29872895,29872896,29872898}.out
tail -n 20 -F slurm-29872894.out


### Model comparison (0-shot)

| Model | How it classifies | Run |
| --- | --- | --- |
| `Qwen/Qwen3-4B` | Generates a class name (`prompt1`) | Already done, **do not rerun**. |
| `google/gemma-4-E4B-it` | Generates a class name (`prompt1`), with the same settings as Qwen | `generate-0-shot.sh` |
| `AlexWortega/openjev/qwen3.5-4b-nli-v5` | Scores one hypothesis per emotion and picks the one with the highest entailment probability | `openjev-0-shot.sh` |

Gemma 4 E4B (about 16 GB of weights, so the first run also needs time to download them):

sbatch --time=01:00:00 part3/generate-0-shot.sh --emotions --model_name google/gemma-4-E4B-it --answer_format class_name --prompt prompt1

OpenJev 4B (about 9 GB of weights):

sbatch part3/openjev-0-shot.sh --emotions

OpenJev is not a text generator, so it has no prompt, answer format, demonstrations, temperature or retries, and its answers are never unparseable. `openjev-0-shot.sh` only accepts `--emotions` and `--model_name`. It scores each text against six hypotheses, e.g. `The answer to "Which emotion does the text express?" is joy: joy`. This is the template from the authors' `openjev_decide.py`. We did not tune its wording on our data. The weights are pinned to one version of the model repository.

Before the full run, the OpenJev job checks one easy true pair and one easy false pair. Its log should say `Sanity check, P(entailment): <high>, <low>`. If the check fails, the job stops without saving any predictions.

The notebook reads these folders in `part3/predictions/0-shot/class_names/`:

* `Qwen%2FQwen3-4B/emotions/by-prompt/prompt1/`
* `google%2Fgemma-4-E4B-it/emotions/by-prompt/prompt1/`
* `AlexWortega%2Fopenjev%2Fqwen3.5-4b-nli-v5/emotions/`


### Fine-tuning experiments (LoRA, class names, prompt1)

All commands run from the repository root. `fine-tuning.sh` and the `generate-ft-*.sh` scripts accept these extra options. The other scripts reject them.

| Option | What it controls |
| --- | --- |
| `--run_name NAME` | Keeps the adapters and predictions of each run apart. Training stops if the run already has an adapter for a requested fold. |
| `--split tuning\|cv\|test` | Data to use (default `cv`). Training accepts `tuning` and `cv`. `test` evaluates all five CV adapters on the test set. |
| `--fold N` | Train or evaluate one fold (0 to 4). |
| `--learning_rate X` | Default `2e-4`. |
| `--lora_r N` | Default `8`. Alpha is always `2r`. |
| `--lora_targets attention\|attention-mlp` | Layers that get LoRA weights. Default `attention` (Q/K/V/O). |
| `--num_train_epochs N` | Default `1`. |
| `--train_batch_size N` | Default `64`. |
| `--train_seed N` | Adapter initialisation, data order and dropout. Default `0`. |
| `--max_steps N` | Stop early, for profiling. Also counts the FLOPs of full fine-tuning on 4 examples, without training that way. |
| `--gradient_checkpointing` | Uses less memory but more FLOPs. Off by default. |

Training settings (the last eight rows) and `--split tuning` need a `--run_name`. Evaluation ignores training settings, so both jobs can share the same options.

**Data rules:** choose settings on the `tuning` split only (an 80/20 split of fold 0's training texts). Use the `cv` folds for the final comparison, the test set once at the end, and devtest only for error analysis.

#### Setup (once)

    uv sync
    python part3/create_datasets.py --emotions --tuning_split

The second command reads the existing CV folds and only writes `tuning_set.pkl`.

Optional, to also record GPU energy (otherwise `energy_joules` is `null`):

    uv pip install nvidia-ml-py

`uv sync` removes this package again, because it is not in `pyproject.toml`.

#### Stage 0: check the pipeline and profile

Train for 50 steps at two batch sizes, then load the first adapter and evaluate it. The scores do not matter here. Batch size 64 may run out of memory, which is also a result.

```bash
base=(--emotions --model_name Qwen/Qwen3-4B --prompt prompt1 --answer_format class_name --split tuning)
job_id=$(sbatch --parsable part3/fine-tuning.sh "${base[@]}" --run_name profile-bs16 --train_batch_size 16 --max_steps 50)
sbatch --dependency="afterok:${job_id}" part3/generate-ft-0-shot.sh "${base[@]}" --run_name profile-bs16
sbatch part3/fine-tuning.sh "${base[@]}" --run_name profile-bs64 --train_batch_size 64 --max_steps 50
```

In each `cost.json`, check that `lora_vs_forward` is about 2 and `full_vs_forward` is about 3. Use the speed and peak memory to choose the batch size and job time limits for the next stages.

#### Where the results are

* **Training:** `part3/lora-models/emotion/by-prompt/prompt1/class_name/runs/<run name>/<tuning or cv>/<model>-fold-<N>/` contains the adapter, `cost.json`, `meta_data.json` and the losses in `trainer_log_history.json`.
* **Predictions:** the usual directory plus `run-<run name>/`, then `tuning/`, `test/` or `ood/` (nothing for `cv`). For `test` and `ood`, the number in the file name is the adapter's fold.
* **Inference cost:** a `cost_*.json` file next to each predictions file. `generate.py` now writes it for every run, including 0-shot and few-shot.

Training time, GPU-hours and energy leave out model loading, evaluation and FLOP counting. Inference measurements include retries but not model loading. Training FLOPs are an estimate: the average per padded token over four batches, multiplied by all padded tokens.

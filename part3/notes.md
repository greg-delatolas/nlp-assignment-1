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
    output_path="part3/predictions/emotion/by-prompt/prompt1/class_name",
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

The job log prints `Saved predictions to ...` with the full output location for each fold. Each run writes one JSON file per evaluated fold. For example, these are paths relative to `part3/predictions/emotion/` for Qwen, fold 0, and `--prompt prompt2`.

| Run | Prediction file |
| --- | --- |
| Zero-shot, letters | `by-prompt/prompt2/qwen-0.5b-instruct_0-shot_0.json` |
| Zero-shot, class names | `by-prompt/prompt2/class_name/qwen-0.5b-instruct_0-shot_0.json` |
| One example per class, class names | `by-prompt/prompt2/class_name/qwen-0.5b-instruct_few-shot_0.json` |
| Two examples per class, class names | `by-prompt/prompt2/class_name/examples-per-class-2/qwen-0.5b-instruct_few-shot_0.json` |

AG News uses `part3/predictions/`. OOD and paraphrase evaluation add `ood/` and `paraphrases/`, respectively, just before the filename. Fine-tuned Qwen predictions use `qwen-0.5b-instruct-ft-lora` as the model label. Pass the directory containing the JSON files to `evaluate_predictions`.

Runs that resolve to the same path overwrite the previous JSON for that fold. Use a new prompt key if you edit a template and want to keep both versions. A different script name alone does not create a separate result if both scripts evaluate the same data with the same effective settings. An `ADAPTER_PATH` or `INPUT_PARAPHRASED_PATH` override also reuses the output location for those settings.

### Fine-tuning and evaluation

Train an adapter, then evaluate it with the same dataset, model, prompt, answer format, and count. From Bash, the Slurm dependency runs evaluation after training succeeds.

```bash
options=(--emotions --model_name qwen-0.5b-instruct --prompt prompt2 --answer_format class_name --num_examples_per_class 2)
job_id=$(sbatch --parsable part3/fine-tuning.sh "${options[@]}")
sbatch --dependency="afterok:${job_id}" part3/generate-ft-0-shot.sh "${options[@]}"
sbatch --dependency="afterok:${job_id}" part3/generate-ft-0-shot-ood.sh "${options[@]}"
```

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

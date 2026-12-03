from hashlib import sha256
from pathlib import Path
from urllib.parse import quote


MODEL_ALIASES = {
    "qwen-0.5b-instruct": "Qwen/Qwen2.5-0.5B-Instruct",
    "llama-3b-instruct": "meta-llama/Llama-3.2-3B-Instruct",
}
LEGACY_LORA_NAME = "qwen-0.5b-instruct-ft-lora"


def model_source(model_name):
    """Return a local checkpoint path or Hub ID accepted by Transformers."""
    if model_name == LEGACY_LORA_NAME:
        model_name = "qwen-0.5b-instruct"
    path = Path(model_name).expanduser()
    if path.is_dir():
        return str(path.resolve())
    return MODEL_ALIASES.get(model_name, model_name)


def model_label(model_name):
    """Name outputs consistently across aliases, Hub IDs, and local paths."""
    source = model_source(model_name)
    if Path(source).is_absolute():
        # Keep paths short and distinguish checkpoints with the same directory name.
        digest = sha256(source.encode()).hexdigest()[:16]
        label = "local+" + quote(Path(source).name, safe="")[:80] + "+" + digest
    else:
        label = next((name for name, repo in MODEL_ALIASES.items() if repo == source),
                     quote(source, safe=""))
    return label


def prediction_label(model_name, *, use_adapter=False):
    label = model_label(model_name)
    if use_adapter or model_name == LEGACY_LORA_NAME:
        return LEGACY_LORA_NAME if label == "qwen-0.5b-instruct" else label + "+lora"
    return label


def prediction_directory(root, model_name, instruction_type, *, dataset, answer_format="letter",
                         prompt="", num_examples_per_class=1, split="", use_adapter=False,
                         allow_legacy=False, temperature=None, run_name=""):
    """Directory containing this run's fold JSON files. Readers can opt into the older layout."""
    model = prediction_label(model_name, use_adapter=use_adapter)
    folder = "class_names" if answer_format == "class_name" else "abc"
    model_dir = Path(root) / instruction_type / folder / model
    dataset_dir = "emotions" if dataset == "emotion" else "ag_news"
    prompt_dir = Path("by-prompt") / prompt if prompt else Path()
    count_dir = f"examples-per-class-{num_examples_per_class}" if num_examples_per_class > 1 else ""
    # Greedy runs (no temperature) have no extra folder. ":g" makes 1 and 1.0 share one folder.
    temperature_dir = f"temperature-{float(temperature):g}" if temperature is not None else ""
    # Named fine-tuning runs keep their predictions apart, e.g. run-r8-lr1e-4/tuning
    run_dir = f"run-{run_name}" if run_name else ""
    suffix = prompt_dir / count_dir / temperature_dir / run_dir / split
    path = model_dir / dataset_dir / suffix

    # The older layouts only ever held greedy runs without a run name
    if allow_legacy and temperature is None and not run_name:
        pattern = f"{model}_{instruction_type}_*.json"
        if not any(path.glob(pattern)):
            if dataset == "emotion":
                previous = model_dir / suffix
                if any(previous.glob(pattern)):
                    return previous
            old_dataset_dir = "emotion" if dataset == "emotion" else ""
            format_dir = "class_name" if answer_format == "class_name" else ""
            legacy = Path(root) / old_dataset_dir / prompt_dir / format_dir / count_dir / split
            if any(legacy.glob(pattern)):
                return legacy
    return path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Print the output directory for a Part 3 prediction job")
    parser.add_argument("model_name")
    parser.add_argument("instruction_type", choices=("0-shot", "few-shot"))
    parser.add_argument("--dataset", choices=("emotion", "ag_news"), required=True)
    parser.add_argument("--answer_format", choices=("letter", "class_name"), default="letter")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--num_examples_per_class", type=int, default=1)
    parser.add_argument("--split", choices=("ood", "ood_normalised", "typos_10", "typos_20", "typos_40", "paraphrases", "tuning", "test"), default="")
    parser.add_argument("--use_adapter", action="store_true")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--run_name", default="")
    print(prediction_directory("part3/predictions", **vars(parser.parse_args())))

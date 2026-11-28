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

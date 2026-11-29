import argparse
import json
from pathlib import Path


CATALOG = Path(__file__).resolve().parents[1] / "prompts.json"
DEFAULT_CLASS_NAMES = ["World", "Sports", "Business", "Science/Technology"]  # AG News label order
DEFAULT_TASK_DESCRIPTION = "You are a bot that predicts the category of a news article."
DEFAULT_TEMPLATE = (
    "{task_description}\nThe options are: {options}.\n"
    "Just respond with the letter of the category ({letters})."
)


def class_letters(class_names: list) -> list:
    # Label id i <-> letter chr(ord("A") + i), e.g. 6 classes -> A..F
    return [chr(ord("A") + i) for i in range(len(class_names))]


def build_instruction(class_names=DEFAULT_CLASS_NAMES, task_description=DEFAULT_TASK_DESCRIPTION,
                      template=DEFAULT_TEMPLATE):
    letters = class_letters(class_names)
    options = ", ".join(f"({letter}) {name}" for letter, name in zip(letters, class_names))
    return template.format(task_description=task_description, options=options, letters="/".join(letters))


def load_prompt(key, class_names, task_description):
    with CATALOG.open(encoding="utf-8") as catalog:
        prompts = json.load(catalog)
    if not isinstance(prompts, dict):
        raise ValueError(f"{CATALOG.name} must contain an object mapping keys to prompt strings")
    if key not in prompts:
        raise ValueError(f"Unknown prompt {key!r}. Available keys: {', '.join(prompts)}")
    if key in (".", "..") or "/" in key:
        raise ValueError("Prompt keys must be a single directory name")
    template = prompts[key]
    if not isinstance(template, str) or not template.strip():
        raise ValueError(f"Prompt {key!r} must be a nonempty string")
    return build_instruction(class_names, task_description, template)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render a named prompt for a Part 3 generation job")
    parser.add_argument("key")
    parser.add_argument("--class_names", nargs="+", default=DEFAULT_CLASS_NAMES)
    parser.add_argument("--task_description", default=DEFAULT_TASK_DESCRIPTION)
    args = parser.parse_args()
    try:
        print(load_prompt(args.key, args.class_names, args.task_description))
    except (OSError, ValueError, KeyError, IndexError, AttributeError) as exc:
        parser.error(f"{CATALOG.name}: {exc}")

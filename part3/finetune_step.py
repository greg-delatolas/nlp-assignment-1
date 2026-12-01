"""One step of the automatic fine-tuning pipeline (submitted by run-finetuning.sh).

All jobs are submitted together, so each step works out its settings when it starts, from the results
of the steps before it. A finished run with the same settings is skipped, so the pipeline can be rerun.

Rules (macro-F1 on the tuning split):
    learning rate  highest macro-F1
    rank, epochs   the more expensive option must win by more than TIE, otherwise the cheaper one is used
"""
import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "utils2"))
from model_names import model_label, prediction_directory, prediction_label  # noqa: E402

MODEL = "qwen-0.5b-instruct"
BATCH_SIZE = 16
LEARNING_RATES = ["5e-5", "1e-4", "2e-4"]
RANKS = (8, 32)    # (cheaper, more expensive)
EPOCHS = (1, 3)    # (cheaper, more expensive)
TIE = 0.005        # same size as the ROPE
FOLDS = range(5)
PROFILE_STEPS = 50

TASK = ["--emotions", "--model_name", MODEL, "--prompt", "prompt1", "--answer_format", "class_name"]
LORA_ROOT = Path("part3/lora-models/emotion/by-prompt/prompt1/class_name/runs")
SELECTION_FILE = Path("part3/lora-models/emotion/selected-settings.json")


@dataclass(frozen=True)
class Settings:
    learning_rate: str
    rank: int
    epochs: int

    @property
    def run_name(self):
        return f"r{self.rank}-lr{self.learning_rate}-attn-ep{self.epochs}"  # same names as in notes.md


def run_script(script, *options):
    command = ["bash", f"part3/{script}", *TASK, *map(str, options)]
    print("+", " ".join(command), flush=True)
    # An ADAPTER_PATH left over from the login shell would make evaluation load other adapters
    env = {k: v for k, v in os.environ.items() if k != "ADAPTER_PATH"}
    subprocess.run(command, check=True, env=env)


def adapter_dir(run_name, split, fold):
    return LORA_ROOT / run_name / split / f"{model_label(MODEL)}-fold-{fold}"


def check_settings(folder, settings, batch_size, max_steps, seed):
    """Stop if a finished run used other settings than this step needs."""
    meta = json.loads((folder / "meta_data.json").read_text())
    cost = json.loads((folder / "cost.json").read_text())
    train, lora = meta["train_config"], meta["lora_config"]
    found = {
        "learning rate": float(train["learning_rate"]),
        "epochs": float(train["num_train_epochs"]),
        "batch size": train["per_device_train_batch_size"],
        "max steps": train["max_steps"],
        "rank": lora["r"],
        "alpha": lora["lora_alpha"],
        "LoRA layers": sorted(set(re.findall(r"\w+_proj", str(lora["target_modules"])))),
        "training seed": meta["train_seed"],
        "gradient checkpointing": cost["gradient_checkpointing"],
    }
    expected = {
        "learning rate": float(settings.learning_rate),
        "epochs": float(settings.epochs),
        "batch size": batch_size,
        "max steps": max_steps,
        "rank": settings.rank,
        "alpha": 2 * settings.rank,
        "LoRA layers": ["k_proj", "o_proj", "q_proj", "v_proj"],
        "training seed": seed,
        "gradient checkpointing": False,
    }
    different = [f"  {k}: found {found[k]}, expected {expected[k]}" for k in expected if found[k] != expected[k]]
    if different:
        raise SystemExit(f"{folder} was trained with other settings:\n" + "\n".join(different)
                         + "\nMove this folder away (and its predictions), then rerun the pipeline.")


def train(run_name, split, fold, settings, *, batch_size=BATCH_SIZE, max_steps=-1, seed=0):
    folder = adapter_dir(run_name, split, fold)
    if (folder / "cost.json").exists():  # written last, so the run is complete
        check_settings(folder, settings, batch_size, max_steps, seed)
        print(f"Already trained, skipping: {folder}", flush=True)
        return
    if (folder / "lora-adapter").exists():
        raise SystemExit(f"{folder} is incomplete (no cost.json). Move it away, then rerun the pipeline.")
    options = ["--run_name", run_name, "--split", split, "--fold", fold,
               "--train_batch_size", batch_size, "--learning_rate", settings.learning_rate,
               "--lora_r", settings.rank, "--num_train_epochs", settings.epochs, "--train_seed", seed]
    if max_steps > 0:
        options += ["--max_steps", max_steps]
    run_script("fine-tuning.sh", *options)


def predictions_path(run_name, split):
    return prediction_directory("part3/predictions", MODEL, "0-shot", dataset="emotion", answer_format="class_name",
                                prompt="prompt1", split="" if split == "cv" else split,
                                use_adapter=True, run_name=run_name)


def predict(run_name, split, folds):
    """split is tuning, cv, test or ood. Each fold's adapter has its own predictions file."""
    folder = predictions_path(run_name, split)
    adapter_split = "tuning" if split == "tuning" else "cv"
    name = f"{prediction_label(MODEL, use_adapter=True)}_0-shot"

    def is_done(fold):
        # The cost file is written last. Predictions older than their adapter belong to a previous one.
        cost = folder / f"cost_{name}_{fold}.json"
        adapter = adapter_dir(run_name, adapter_split, fold) / "cost.json"
        return (cost.exists() and (folder / f"{name}_{fold}.json").exists()
                and cost.stat().st_mtime >= adapter.stat().st_mtime)

    if all(is_done(fold) for fold in folds):
        print(f"Already predicted, skipping: {folder}", flush=True)
        return
    options = ["--run_name", run_name]
    if len(folds) == 1:
        options += ["--fold", folds[0]]
    if split == "ood":
        run_script("generate-ft-0-shot-ood.sh", *options)
    else:
        run_script("generate-ft-0-shot.sh", *options, "--split", split)


def tuning_f1(settings):
    from eval_analysis_utils import evaluate_predictions  # slow import, only needed here

    check_settings(adapter_dir(settings.run_name, "tuning", 0), settings, BATCH_SIZE, -1, 0)
    folder = predictions_path(settings.run_name, "tuning")
    scores = evaluate_predictions(folder, MODEL, "0-shot", print_results=False, labels=list(range(6)),
                                  use_adapter=True)
    if "0" not in scores:
        raise SystemExit(f"No tuning predictions in {folder}")
    return scores["0"]["f1"]


def choose_learning_rate(f1=tuning_f1):
    return max(LEARNING_RATES, key=lambda lr: f1(Settings(lr, RANKS[0], EPOCHS[0])))


def cheaper_unless_better(cheap, expensive, f1=tuning_f1):
    return expensive if f1(expensive) - f1(cheap) > TIE else cheap


def choose_rank(learning_rate, f1=tuning_f1):
    cheap, expensive = (Settings(learning_rate, rank, EPOCHS[0]) for rank in RANKS)
    return cheaper_unless_better(cheap, expensive, f1).rank


def choose_final(learning_rate, rank, f1=tuning_f1):
    cheap, expensive = (Settings(learning_rate, rank, epochs) for epochs in EPOCHS)
    return cheaper_unless_better(cheap, expensive, f1)


def tune(settings):
    train(settings.run_name, "tuning", 0, settings)
    predict(settings.run_name, "tuning", [0])
    print(f"{settings.run_name}: tuning macro-F1 {tuning_f1(settings):.4f}", flush=True)


def save_selection(learning_rate, rank):
    chosen = choose_final(learning_rate, rank)
    candidates = [Settings(lr, RANKS[0], EPOCHS[0]) for lr in LEARNING_RATES]
    candidates += [Settings(learning_rate, RANKS[1], EPOCHS[0]), Settings(learning_rate, rank, EPOCHS[1])]
    selection = {
        "chosen": asdict(chosen),
        "batch_size": BATCH_SIZE,
        "tie_threshold": TIE,
        "tuning_macro_f1": {s.run_name: tuning_f1(s) for s in candidates},
    }
    SELECTION_FILE.write_text(json.dumps(selection, indent=2))
    print(f"Saved {SELECTION_FILE}:\n{json.dumps(selection, indent=2)}", flush=True)


def selected_settings():
    if not SELECTION_FILE.exists():
        raise SystemExit(f"{SELECTION_FILE} not found: the tune-epochs step creates it")
    return Settings(**json.loads(SELECTION_FILE.read_text())["chosen"])


def check_profile(cost):
    comparison = cost.get("full_fine_tuning_comparison")
    if "flops_error" in cost or comparison is None:
        raise SystemExit(f"FLOP counting failed: {cost.get('flops_error')}")
    lora, full = comparison["lora_vs_forward"], comparison["full_vs_forward"]
    if not (1.8 <= lora <= 2.3 and 2.7 <= full <= 3.3):
        raise SystemExit(f"Unexpected FLOP ratios: LoRA {lora:.2f} (expected about 2), full {full:.2f} (about 3)")
    print(f"Profile OK: LoRA {lora:.2f}x, full fine-tuning {full:.2f}x a forward pass", flush=True)


def profile(batch_size):
    run_name = f"profile-bs{batch_size}"
    train(run_name, "tuning", 0, Settings("2e-4", 8, 1), batch_size=batch_size, max_steps=PROFILE_STEPS)
    if batch_size == BATCH_SIZE:  # the other batch size only measures speed and memory
        predict(run_name, "tuning", [0])
        check_profile(json.loads((adapter_dir(run_name, "tuning", 0) / "cost.json").read_text()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    steps.add_parser("profile").add_argument("batch_size", type=int)
    steps.add_parser("tune-lr").add_argument("learning_rate", choices=LEARNING_RATES)
    steps.add_parser("tune-rank")
    steps.add_parser("tune-epochs")
    steps.add_parser("final").add_argument("fold", type=int, choices=FOLDS)
    steps.add_parser("evaluate")
    steps.add_parser("seed").add_argument("seed", type=int)
    args = parser.parse_args()

    if args.step == "profile":
        profile(args.batch_size)
    elif args.step == "tune-lr":
        tune(Settings(args.learning_rate, RANKS[0], EPOCHS[0]))
    elif args.step == "tune-rank":
        tune(Settings(choose_learning_rate(), RANKS[1], EPOCHS[0]))
    elif args.step == "tune-epochs":
        learning_rate = choose_learning_rate()
        rank = choose_rank(learning_rate)
        tune(Settings(learning_rate, rank, EPOCHS[1]))
        save_selection(learning_rate, rank)
    elif args.step == "final":
        train("final", "cv", args.fold, selected_settings())
    elif args.step == "evaluate":
        settings = selected_settings()
        for fold in FOLDS:  # every adapter must exist and use the selected settings
            train("final", "cv", fold, settings)
        for split in ("cv", "test", "ood"):
            predict("final", split, list(FOLDS))
    elif args.step == "seed":
        run_name = f"final-seed{args.seed}"
        train(run_name, "cv", 0, selected_settings(), seed=args.seed)
        predict(run_name, "cv", [0])


if __name__ == "__main__":
    main()

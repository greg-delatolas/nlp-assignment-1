"""Measure first-token letter bias on the Part 3 emotion folds."""

import argparse
import pickle
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from tqdm import tqdm

PART3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PART3))
from utils2.generate import Generation, answer_token_budget, parse_generated_string
from utils2.model_names import model_label
from utils2.prompt_catalog import build_instruction, class_letters

EMOTIONS = ["sadness", "joy", "love", "anger", "fear", "surprise"]
LETTERS = class_letters(EMOTIONS)
INSTRUCTION = build_instruction(EMOTIONS, "You are a bot that predicts the emotion expressed in a text.")

# Published per-fold results from the Answer format section in part3/project.ipynb.
# Each pair contains macro-F1 for generated letters and generated emotion names.
REFERENCES = {
    "qwen-0.5b-instruct": [(0.0177, 0.2398), (0.0157, 0.2384), (0.0187, 0.2439),
                           (0.0162, 0.2424), (0.0197, 0.2435)],
    "Qwen%2FQwen3-4B": [(0.4086, 0.4701), (0.3918, 0.4546), (0.3940, 0.4730),
                         (0.3764, 0.4557), (0.3988, 0.4790)],
}


@torch.inference_mode()
def score_texts(generator, letter_ids, texts, batch_size, description):
    """Measure bare A–F next-token probabilities under the original chat template."""
    scores, top_is_letter = [], []
    for start in tqdm(range(0, len(texts), batch_size), desc=description):
        ids, mask = generator._batch_inputs(texts[start:start + batch_size], INSTRUCTION)
        positions = (mask.long().cumsum(-1) - 1).clamp(min=0)
        output = generator.model(input_ids=ids, attention_mask=mask, position_ids=positions,
                                 logits_to_keep=1, use_cache=False)
        logits = output.logits[:, -1, :].float()
        scores.append(logits.log_softmax(-1).index_select(1, letter_ids).cpu().numpy())
        top_is_letter.append(torch.isin(logits.argmax(-1), letter_ids).cpu().numpy())
    return np.concatenate(scores), np.concatenate(top_is_letter)


def score_frame(indices, texts, logs, top_is_letter):
    frame = pd.DataFrame({"split_index": indices, "text": texts, "top_token_is_letter": top_is_letter})
    for j, letter in enumerate(LETTERS):
        frame[f"log_p_{letter}"] = logs[:, j]
        frame[f"p_{letter}"] = np.exp(logs[:, j])
    return frame


def save_csv(frame, path):
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", newline="",
                            delete=False, suffix=".tmp") as tmp:
        frame.to_csv(tmp, index=False)
    Path(tmp.name).replace(path)


def run_fold(generator, letter_ids, fold, data, args, folder):
    train = data["training"]
    valid = data["validation"]
    valid_texts = [text for text, _ in valid]
    held_out = set(valid_texts)
    eligible = [i for i, (text, _) in enumerate(train) if text not in held_out]
    if len(eligible) < args.calibration_size:
        raise ValueError(f"Fold {fold} has only {len(eligible)} eligible training rows.")
    rng = np.random.default_rng(args.seed + fold)
    sample = np.sort(rng.choice(eligible, args.calibration_size, replace=False))
    train_texts = [train[i][0] for i in sample]
    train_logs, train_top = score_texts(generator, letter_ids, train_texts, args.batch_size,
                                        f"Fold {fold} training sample")
    baseline = train_logs.mean(axis=0, dtype=np.float64)

    logs, valid_top = score_texts(generator, letter_ids, valid_texts, args.batch_size,
                                  f"Fold {fold} validation")
    frame = score_frame(range(len(valid)), valid_texts, logs, valid_top)
    frame["raw"] = logs.argmax(axis=1)
    frame["calibrated"] = (logs - baseline).argmax(axis=1)
    frame["gold"] = [label for _, label in valid]

    summary = {"fold": fold, "n_validation": len(valid)}
    for method in ("raw", "calibrated"):
        summary[method] = f1_score(frame["gold"], frame[method], labels=range(len(LETTERS)),
                                   average="macro", zero_division=0)
    summary["gain"] = summary["calibrated"] - summary["raw"]
    reference = REFERENCES.get(model_label(args.model))
    if reference and fold < len(reference):
        summary["generated_letter"], summary["generated_name"] = reference[fold]
    summary["top_token_is_letter"] = valid_top.mean()
    summary["mean_letter_probability_mass"] = np.exp(logs).sum(axis=1).mean()

    folder.mkdir(parents=True, exist_ok=True)
    save_csv(score_frame(sample, train_texts, train_logs, train_top), folder / "training_sample.csv")
    save_csv(pd.DataFrame({"letter": LETTERS, "emotion": EMOTIONS, "mean_log_p": baseline}),
             folder / "baseline.csv")
    save_csv(frame, folder / "validation.csv")
    save_csv(pd.DataFrame([summary]), folder / "summary.csv")
    print(f"Fold {fold}: raw {summary['raw']:.4f}, calibrated {summary['calibrated']:.4f}, "
          f"gain {summary['gain']:+.4f}. Saved to {folder}")



def run_hint_fold(generator, fold, data, batch_size, folder):
    """Compare the first greedy answer on identical rows, before any parsing retries."""
    texts = [text for text, _ in data["validation"]]
    gold = [label for _, label in data["validation"]]
    detail = pd.DataFrame({"split_index": range(len(texts)), "text": texts, "gold": gold})
    hint = f" ({'/'.join(LETTERS)})"
    assert INSTRUCTION.endswith(hint + ".")
    prefix = INSTRUCTION.removesuffix(hint + ".")
    prompts = {"original": INSTRUCTION, "reversed": prefix + f" ({'/'.join(reversed(LETTERS))}).",
               "removed": prefix + "."}
    budget = answer_token_budget(generator.tokenizer, LETTERS)
    rows = []
    for condition, prompt in prompts.items():
        answers = []
        for start in tqdm(range(0, len(texts), batch_size), desc=f"Fold {fold} {condition} hint"):
            _, strings = generator.generate_greedy_batch(texts[start:start + batch_size], prompt,
                                                          max_new_tokens=budget)
            answers.extend(strings)
        labels = np.array([parse_generated_string(answer, EMOTIONS) for answer in answers])
        detail[f"{condition}_answer"] = answers
        detail[condition] = labels
        old_f = detail["original"].eq(LETTERS.index("F"))
        row = {"fold": fold, "hint": condition, "instruction": prompt, "n": len(texts),
               "macro_f1": f1_score(gold, labels, labels=range(6), average="macro", zero_division=0),
               "original_F": int(old_f.sum()), "original_F_to_A": int((old_f & (labels == 0)).sum()),
               "changed": int((labels != detail["original"]).sum()), "invalid": int((labels == -1).sum())}
        row.update({letter: int((labels == i).sum()) for i, letter in enumerate(LETTERS)})
        rows.append(row)
    folder.mkdir(parents=True, exist_ok=True)
    save_csv(detail, folder / "hint_answers.csv")
    summary = pd.DataFrame(rows)
    save_csv(summary, folder / "hint_summary.csv")
    print(summary.drop(columns="instruction").to_string(index=False))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=["calibration", "hints"], default="calibration")
    parser.add_argument("--model", default="qwen-0.5b-instruct", help="Part 3 alias, Hub ID or local checkpoint")
    parser.add_argument("--folds", type=int, nargs="+", help="Validation folds (default: all saved folds)")
    parser.add_argument("--calibration-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    if args.seed < 0 or min(args.calibration_size, args.batch_size) < 1:
        parser.error("Use a nonnegative seed and positive calibration and batch sizes.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Submit the GPU launcher or use --device cpu for a local run.")
    path = PART3 / "data" / "emotion" / "cross_validation_sets.pkl"
    if not path.is_file():
        parser.error(f"Missing {path}. Run python part3/create_datasets.py --emotions first.")
    with path.open("rb") as f:
        folds = pickle.load(f)[0]
    if args.folds is None:
        args.folds = sorted(folds)
    if set(args.folds).difference(folds):
        parser.error(f"Available folds: {sorted(folds)}")
    name = model_label(args.model)
    out = Path(__file__).resolve().parent / "results" / name / f"seed-{args.seed}_calibration-{args.calibration_size}"
    print(f"Model: {args.model} | Device: {args.device} | Folds: {args.folds}")
    print(INSTRUCTION)
    generator = Generation(args.model, device=args.device)
    if args.experiment == "hints":
        for fold in args.folds:
            folder = Path(__file__).resolve().parent / "results" / name / "letter_hints" / f"fold-{fold}"
            run_hint_fold(generator, fold, folds[fold], args.batch_size, folder)
        return
    encoded = [generator.tokenizer.encode(letter, add_special_tokens=False) for letter in LETTERS]
    if any(len(ids) != 1 for ids in encoded) or len({ids[0] for ids in encoded}) != len(LETTERS):
        raise ValueError(f"Expected six distinct single-token letters, got {encoded}")
    letter_ids = torch.tensor([ids[0] for ids in encoded], device=args.device)
    for fold in args.folds:
        run_fold(generator, letter_ids, fold, folds[fold], args, out / f"fold-{fold}")


if __name__ == "__main__":
    main()

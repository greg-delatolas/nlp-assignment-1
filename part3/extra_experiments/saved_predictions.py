"""Score reviewed paraphrases and count generated letters from saved Part 3 predictions."""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score

PART3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PART3))
from utils2.model_names import prediction_directory, prediction_label

SMALL = "qwen-0.5b-instruct"
LARGE = "Qwen/Qwen3-4B"
LETTERS = list("ABCDEF")
REVIEWERS = ["paraphrase_check_A_open_ai.csv", "paraphrase_check_B_claude.csv"]


def predictions(model, fold, answer_format, *, adapter=False, split=""):
    filename = f"{prediction_label(model, use_adapter=adapter)}_0-shot_{fold}.json"
    prompts = ["prompt1"] if adapter else (["", "prompt1"] if answer_format == "letter" else ["prompt1", ""])
    candidates = []
    for prompt in prompts:
        folder = prediction_directory(PART3 / "predictions", model, "0-shot", dataset="emotion",
                                      answer_format=answer_format, prompt=prompt, use_adapter=adapter,
                                      run_name="final" if adapter else "", split=split, allow_legacy=True)
        path = folder / filename
        if path.is_file():
            records = json.loads(path.read_text())
            rows = pd.DataFrame([records[str(i)] for i in range(len(records))])
            if not rows["label"].isin(range(6)).all() or not rows["predicted_label"].isin(range(-1, 6)).all():
                raise ValueError(f"Unexpected label in {path}")
            return rows
        candidates.append(str(path))
    raise FileNotFoundError("Missing predictions. Looked for " + " or ".join(candidates))


def accepted_pairs():
    reviews = []
    for name in REVIEWERS:
        sheet = pd.read_csv(PART3 / "annotations" / name, keep_default_na=False).set_index("item", verify_integrity=True)
        sheet["same_emotion"] = sheet["same_emotion"].str.strip().str.lower()
        if len(sheet) != 60 or not sheet["same_emotion"].isin(["yes", "no", "unsure"]).all():
            raise ValueError(f"Incomplete or invalid emotion review in {name}")
        reviews.append(sheet.sort_index())
    a, b = reviews
    if not a[["original", "paraphrase"]].equals(b[["original", "paraphrase"]]):
        raise ValueError("Reviewers' item IDs or texts differ.")
    keep = a["same_emotion"].eq("yes") & b["same_emotion"].eq("yes")
    print(f"Both reviewers accepted {keep.sum()} of {len(a)} pairs.")
    return a.loc[keep, ["original", "paraphrase"]]


def paraphrase_drop():
    accepted = accepted_pairs()
    path = PART3 / "data/emotion/paraphrases/DipperParaphraser/0/paraphrases.json"
    pairs = pd.DataFrame(json.loads(path.read_text())).loc[accepted.index]
    if not (pairs["sentence"].equals(accepted["original"])
            and pairs["paraphrased_sentence"].equals(accepted["paraphrase"])):
        raise ValueError("Accepted review texts do not match the saved DIPPER items.")
    scores = []
    for system, adapter in [("0.5B zero-shot", False), ("0.5B LoRA", True)]:
        row = {"system": system, "pairs": len(pairs)}
        for variant, split, indices, column in [
            ("original", "", pairs["original_order_idx"], "sentence"),
            ("paraphrase", "paraphrases", pairs.index, "paraphrased_sentence"),
        ]:
            records = predictions(SMALL, 0, "class_name", adapter=adapter, split=split).loc[indices]
            if (records["sentence"].tolist() != pairs[column].tolist()
                    or records["label"].tolist() != pairs["label"].tolist()):
                raise ValueError(f"{system}: {variant} texts or gold labels do not match the reviewed pairs.")
            row[variant] = f1_score(records["label"], records["predicted_label"], labels=range(6),
                                    average="macro", zero_division=0)
        row["drop"] = row["original"] - row["paraphrase"]
        scores.append(row)
    return pd.DataFrame(scores)


def letter_distribution():
    rows = []
    for fold in range(5):
        large = predictions(LARGE, fold, "letter")
        systems = [("Qwen3-4B", large)]
        try:
            small = predictions(SMALL, fold, "letter")
        except FileNotFoundError:
            print(f"Fold {fold}: optional 0.5B generated-letter comparison unavailable.")
        else:
            if not large[["sentence", "label"]].equals(small[["sentence", "label"]]):
                raise ValueError(f"Letter predictions use different validation rows in fold {fold}.")
            systems.append(("Qwen2.5-0.5B", small))
        for system, records in systems:
            counts = records["predicted_label"].value_counts()
            for label, letter in enumerate(["Invalid", *LETTERS], start=-1):
                count = int(counts.get(label, 0))
                rows.append({"system": system, "fold": fold, "letter": letter, "count": count,
                             "share": count / len(records), "n": len(records),
                             "gold_share": records["label"].eq(label).mean()})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", choices=["all", "paraphrases", "letters"], default="all")
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent / "results" / "saved_predictions"
    missing = []
    for analysis, calculate in [("paraphrases", paraphrase_drop), ("letters", letter_distribution)]:
        if args.analysis not in ("all", analysis):
            continue
        try:
            result = calculate()
        except FileNotFoundError as exc:
            missing.append(f"{analysis}: {exc}")
            continue
        folder.mkdir(parents=True, exist_ok=True)
        result.to_csv(folder / f"{analysis}.csv", index=False)
        print(result.to_string(index=False) if analysis == "paraphrases" else
              result.pivot(index=["system", "fold"], columns="letter", values="share").round(4).to_string())
        print(f"Saved {folder / (analysis + '.csv')}")
    if missing:
        parser.exit(1, "\n".join(missing) + "\n")


if __name__ == "__main__":
    main()

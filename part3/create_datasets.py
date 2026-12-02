"""Create the pickled datasets used by the part3 job scripts.

Usage (from the repository root):
    python part3/create_datasets.py              # AG News  -> part3/data/          (tutorial)
    python part3/create_datasets.py --emotions   # emotion  -> part3/data/emotion/  (project)
    python part3/create_datasets.py --emotions --tuning_split   # only add tuning_set.pkl (see below)
    python part3/create_datasets.py --emotions --normalised_ood # only add ood_set_normalised.pkl (see below)

Every pickle has the layout the utils scripts expect:
    [ {fold: {"training": [(text, label), ...], "validation": [(text, label), ...]}, ...} ]

AG News (same as tutorial.ipynb):
    cross_validation_sets.pkl  k-fold CV over the AG News training split
    ood_set.pkl                BBC news (entertainment removed), labels mapped to AG News ids

Emotion (dair-ai/emotion, same pool/devtest as part2/project.ipynb):
    cross_validation_sets.pkl  k-fold CV over train+validation minus the devtest set
    devtest_set.pkl            fold 0 = {training: CV pool, validation: 100-per-class devtest}
    test_set.pkl               fold 0 = {training: CV pool, validation: official test split}
    ood_set.pkl                GoEmotions single-label examples whose label is one of the 6 classes

Fine-tuning hyperparameters (--tuning_split reads the saved CV folds and never changes them):
    tuning_set.pkl             fold 0 = stratified 80/20 split of CV fold 0's *training* texts, so
                               fold 0's validation texts are not used to choose hyperparameters

OOD texts in the style of the training texts (--normalised_ood reads ood_set.pkl and never changes it):
    ood_set_normalised.pkl     same examples and labels, normalised with normalise_like_emotion()
"""
import argparse
import os
import pickle
import sys
from pathlib import Path

import re

import numpy as np
from datasets import concatenate_datasets, load_dataset
from sklearn.model_selection import train_test_split

PART3_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PART3_DIR.parent))
import part1  # noqa: E402

EMOTION_CLASSES = ["sadness", "joy", "love", "anger", "fear", "surprise"]  # dair-ai/emotion label order


def save(obj, path):
    os.makedirs(path.parent, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    print(f"Saved {path}")


def cv_sets(pairs, num_folds, seeds):
    return [part1.experiment.cross_validation_split(pairs=pairs, k=num_folds, seed=s) for s in seeds]


def summary(name, pairs):
    labels, counts = np.unique([l for _, l in pairs], return_counts=True)
    print(f"{name}: {len(pairs)} examples, per label {dict(zip(labels.tolist(), counts.tolist()))}")


def create_ag_news(out_dir, num_folds, seeds):
    dataset = load_dataset("fancyzhx/ag_news")
    pairs = list(zip(dataset["train"]["text"], dataset["train"]["label"]))
    summary("AG News train", pairs)
    save(cv_sets(pairs, num_folds, seeds), out_dir / "cross_validation_sets.pkl")

    # OOD: BBC news, entertainment has no AG News counterpart
    ood = load_dataset("SetFit/bbc-news")
    mapping = {"politics": 0, "sport": 1, "business": 2, "tech": 3, "entertainment": -1}

    def mapped(split):
        return [(x["text"], mapping[x["label_text"]]) for x in ood[split] if mapping[x["label_text"]] != -1]

    ood_train, ood_test = mapped("train"), mapped("test")
    summary("BBC OOD test", ood_test)
    save([{0: {"training": ood_train, "validation": ood_test}}], out_dir / "ood_set.pkl")


def create_emotion(out_dir, num_folds, seeds, devtest_per_class, devtest_seed):
    dataset = load_dataset("dair-ai/emotion", "split")
    assert dataset["train"].features["label"].names == EMOTION_CLASSES

    # Same pool and devtest hold-out as part2/project.ipynb
    pool = concatenate_datasets([dataset["train"], dataset["validation"]])
    rng = np.random.default_rng(devtest_seed)
    pool_labels = np.asarray(pool["label"])
    devtest_idx = np.sort(np.concatenate([
        rng.choice(np.flatnonzero(pool_labels == l), size=devtest_per_class, replace=False)
        for l in range(len(EMOTION_CLASSES))
    ]))
    train_idx = np.setdiff1d(np.arange(len(pool)), devtest_idx)

    train = pool.select(train_idx)
    devtest = pool.select(devtest_idx)
    train_pairs = list(zip(train["text"], train["label"]))
    devtest_pairs = list(zip(devtest["text"], devtest["label"]))
    test_pairs = list(zip(dataset["test"]["text"], dataset["test"]["label"]))
    summary("emotion CV pool", train_pairs)
    summary("emotion devtest", devtest_pairs)
    summary("emotion test", test_pairs)

    save(cv_sets(train_pairs, num_folds, seeds), out_dir / "cross_validation_sets.pkl")
    save([{0: {"training": train_pairs, "validation": devtest_pairs}}], out_dir / "devtest_set.pkl")
    save([{0: {"training": train_pairs, "validation": test_pairs}}], out_dir / "test_set.pkl")

    # OOD: GoEmotions (Reddit comments) has all 6 classes among its 28 labels.
    # Keep single-label examples whose label is one of ours, remapped to dair-ai ids.
    go = load_dataset("google-research-datasets/go_emotions", "simplified")
    go_names = go["train"].features["labels"].feature.names
    to_ours = {go_names.index(n): i for i, n in enumerate(EMOTION_CLASSES)}

    def mapped(split):
        return [(x["text"], to_ours[x["labels"][0]]) for x in go[split]
                if len(x["labels"]) == 1 and x["labels"][0] in to_ours]

    ood_train, ood_test = mapped("train"), mapped("test")
    summary("GoEmotions OOD test", ood_test)
    save([{0: {"training": ood_train, "validation": ood_test}}], out_dir / "ood_set.pkl")


def normalise_like_emotion(text):
    """Write a text in the style of dair-ai/emotion: lowercase, no apostrophes ("don't" -> "dont"),
    no other punctuation or emoji, and no GoEmotions placeholders such as [NAME]."""
    text = re.sub(r"\[(name|religion)\]", " ", text.lower())
    text = re.sub(r"['\u2019]", "", text)
    text = re.sub(r"[^\w\s]|_", " ", text)
    return " ".join(text.split())


def create_normalised_ood(out_dir):
    path = out_dir / "ood_set.pkl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: create the datasets first (run without --normalised_ood)")
    with open(path, "rb") as f:
        sets = pickle.load(f)
    fold = sets[0][0]
    normalised = {part: [(normalise_like_emotion(text), label) for text, label in fold[part]]
                  for part in ("training", "validation")}
    save([{0: normalised}], out_dir / "ood_set_normalised.pkl")
    for (raw, _), (clean, _) in list(zip(fold["validation"], normalised["validation"]))[:3]:
        print(f"  {raw!r}\n  -> {clean!r}")


def create_tuning_split(out_dir, validation_fraction=0.2, seed=0):
    cv_path = out_dir / "cross_validation_sets.pkl"
    if not cv_path.exists():
        raise FileNotFoundError(f"{cv_path} not found: create the CV folds first (run without --tuning_split)")
    with open(cv_path, "rb") as f:
        pairs = pickle.load(f)[0][0]["training"]
    training, validation = train_test_split(
        pairs, test_size=validation_fraction, random_state=seed, stratify=[label for _, label in pairs]
    )
    summary("tuning training", training)
    summary("tuning validation", validation)
    save([{0: {"training": training, "validation": validation}}], out_dir / "tuning_set.pkl")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--emotions", action="store_true", help="create the dair-ai/emotion datasets instead of AG News")
    parser.add_argument("--num_folds", type=int, default=5)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0], help="one CV split per seed; scripts use the first")
    parser.add_argument("--devtest_per_class", type=int, default=100, help="emotion only (part2 used 100)")
    parser.add_argument("--devtest_seed", type=int, default=0, help="emotion only (part2 used 0)")
    parser.add_argument("--tuning_split", action="store_true",
                        help="only create tuning_set.pkl from the existing CV folds")
    parser.add_argument("--normalised_ood", action="store_true",
                        help="only create ood_set_normalised.pkl from the existing OOD set")
    args = parser.parse_args()

    if args.normalised_ood:
        create_normalised_ood(PART3_DIR / "data" / "emotion" if args.emotions else PART3_DIR / "data")
    elif args.tuning_split:
        create_tuning_split(PART3_DIR / "data" / "emotion" if args.emotions else PART3_DIR / "data")
    elif args.emotions:
        create_emotion(PART3_DIR / "data" / "emotion", args.num_folds, args.seeds,
                       args.devtest_per_class, args.devtest_seed)
    else:
        create_ag_news(PART3_DIR / "data", args.num_folds, args.seeds)

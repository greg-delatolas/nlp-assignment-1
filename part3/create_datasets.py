"""Create the pickled datasets used by the part3 job scripts.

Usage (from the repository root):
    python part3/create_datasets.py              # AG News  -> part3/data/          (tutorial)
    python part3/create_datasets.py --emotions   # emotion  -> part3/data/emotion/  (project)
    python part3/create_datasets.py --emotions --tuning_split   # only add tuning_set.pkl (see below)
    python part3/create_datasets.py --emotions --normalised_ood # only add ood_set_normalised.pkl (see below)
    python part3/create_datasets.py --emotions --typos          # only add test_typos_*.pkl (see below)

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

Typo stress test (--typos reads test_set.pkl and never changes it):
    test_typos_10.pkl, _20, _40   the test texts with a typo in about 10/20/40% of the words of 3+ letters,
                                  same labels and order; the typos of a lower rate are kept at higher rates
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


TYPO_RATES = (10, 20, 40)   # percent of the words of 3+ letters that get one typo
KEYBOARD_ROWS = ("qwertyuiop", "asdfghjkl", "zxcvbnm")
KEYBOARD_ROW_OFFSETS = (0.0, 0.25, 0.75)


def keyboard_neighbours():
    """Letters next to each letter on a QWERTY keyboard (same row and the rows above and below)."""
    position = {c: (r, i + KEYBOARD_ROW_OFFSETS[r]) for r, row in enumerate(KEYBOARD_ROWS) for i, c in enumerate(row)}
    return {a: [b for b, (rb, xb) in position.items() if b != a and abs(rb - ra) <= 1 and abs(xb - xa) <= 1]
            for a, (ra, xa) in position.items()}


NEIGHBOURS = keyboard_neighbours()


def apply_typo(word, draws):
    """One typo, never on the first letter. draws: 3 numbers in [0, 1) that choose the edit, place and key."""
    edit, place, key = draws
    kind = ("swap", "delete", "substitute", "insert")[int(edit * 4)]
    if kind == "swap":
        # Swap two adjacent different letters after the first (feel -> fele); otherwise substitute
        options = [i for i in range(1, len(word) - 1) if word[i] != word[i + 1]]
        if options:
            i = options[int(place * len(options))]
            return word[:i] + word[i + 1] + word[i] + word[i + 2:]
        kind = "substitute"
    i = 1 + int(place * (len(word) - 1))
    neighbours = NEIGHBOURS.get(word[i])
    if kind == "delete" or not neighbours:
        return word[:i] + word[i + 1:]
    new = neighbours[int(key * len(neighbours))]
    if kind == "substitute":
        return word[:i] + new + word[i + 1:]
    return word[:i + 1] + new + word[i + 1:]   # insert a neighbouring key after letter i


def add_typos(texts, rates, seed=0):
    """{rate: noisy texts}. Every word gets the same random numbers at every rate, and gets a typo when its
    first number is below rate/100, so the typos of a lower rate are kept at higher rates."""
    rng = np.random.default_rng(seed)
    noisy = {rate: [] for rate in rates}
    for text in texts:
        words = text.split()
        draws = rng.random((len(words), 4))
        for rate in rates:
            noisy[rate].append(" ".join(
                apply_typo(w, d[1:]) if len(w) >= 3 and w.isalpha() and d[0] < rate / 100 else w
                for w, d in zip(words, draws)))
    return noisy


def create_typo_sets(out_dir, rates=TYPO_RATES, seed=0):
    path = out_dir / "test_set.pkl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: create the datasets first (run without --typos)")
    with open(path, "rb") as f:
        fold = pickle.load(f)[0][0]
    texts = [t for t, _ in fold["validation"]]
    labels = [l for _, l in fold["validation"]]
    for rate, noisy in add_typos(texts, rates, seed).items():
        eligible = changed = 0
        for clean, new in zip(texts, noisy):
            for a, b in zip(clean.split(), new.split()):
                eligible += len(a) >= 3 and a.isalpha()
                changed += a != b
        print(f"{rate}%: {changed}/{eligible} words of 3+ letters changed ({changed / eligible:.1%})")
        save([{0: {"training": fold["training"], "validation": list(zip(noisy, labels))}}],
             out_dir / f"test_typos_{rate}.pkl")
        if rate == rates[-1]:
            for clean, new in list(zip(texts, noisy))[:3]:
                print(f"  {clean!r}\n  -> {new!r}")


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
    parser.add_argument("--typos", action="store_true",
                        help="only create test_typos_*.pkl from the existing test set (emotion only)")
    args = parser.parse_args()

    if args.typos:
        if not args.emotions:
            parser.error("--typos needs --emotions")
        create_typo_sets(PART3_DIR / "data" / "emotion")
    elif args.normalised_ood:
        create_normalised_ood(PART3_DIR / "data" / "emotion" if args.emotions else PART3_DIR / "data")
    elif args.tuning_split:
        create_tuning_split(PART3_DIR / "data" / "emotion" if args.emotions else PART3_DIR / "data")
    elif args.emotions:
        create_emotion(PART3_DIR / "data" / "emotion", args.num_folds, args.seeds,
                       args.devtest_per_class, args.devtest_seed)
    else:
        create_ag_news(PART3_DIR / "data", args.num_folds, args.seeds)

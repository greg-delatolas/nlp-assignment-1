"""Predictions of the best Project 1 and Project 2 models on the test set and the OOD set.

Run it from the repository root, on the computer that has the saved Project 1 and 2 models:

    python part3/earlier_models.py

The tokenizer and vocabularies were not saved, so they are rebuilt exactly as in the project notebooks.
Before anything else, every model is checked against its saved test score: a model that does not
reproduce its score is not used (a rebuilt vocabulary in a different order would give wrong
predictions without any error).

Systems:
    project1_indicator_logistic   majority vote of the 5 fold models (ties broken at random, seed 0)
    project2_lstm_bi_l2           every saved lstm_bi_l2 model (3 seeds x 3 folds); OOD words that are
                                  not in the vocabulary become <unk>
    project2_lstm_bi_l2_ood_vectors   the same models, with GloVe vectors added for the OOD words
                                  (the way unseen test words were handled in Project 2)

Typo stress test: if part3/data/emotion/test_typos_*.pkl exist (python part3/create_datasets.py --emotions --typos),
project1_indicator_logistic and project2_lstm_bi_l2 also predict them (split typos_10, typos_20, typos_40).
Misspelled words are handled like any unknown word (no extra GloVe vectors).

Output: part3/predictions/earlier/<system>/<split>/<member>.json, with split = test, ood, ood_normalised, typos_*,
in the format of the Project 3 predictions, plus part3/predictions/earlier/summary.json.
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import part1  # noqa: E402
import part2  # noqa: E402

EMOTIONS = ["sadness", "joy", "love", "anger", "fear", "surprise"]
PROJECT1_SYSTEM = "indicator__logistic"
PROJECT2_SYSTEM = "lstm_bi_l2"


def macro_f1(gold, predicted):
    return f1_score(gold, predicted, average="macro", zero_division=0)


def load_emotion():
    """The dair-ai/emotion splits as the projects used them."""
    from datasets import load_dataset

    dataset = load_dataset("dair-ai/emotion", "split")
    pool_texts = list(dataset["train"]["text"]) + list(dataset["validation"]["text"])  # train + validation
    return pool_texts, list(dataset["test"]["text"]), np.asarray(dataset["test"]["label"], dtype=int)


def load_ood(data_dir):
    sets = {}
    for split, name in (("ood", "ood_set.pkl"), ("ood_normalised", "ood_set_normalised.pkl")):
        path = data_dir / name
        if not path.exists():
            hint = "python part3/create_datasets.py --emotions" + (" --normalised_ood" if "normalised" in name else "")
            raise SystemExit(f"{path} not found. Create it with: {hint} (or copy it from the cluster)")
        with open(path, "rb") as f:
            pairs = pickle.load(f)[0][0]["validation"]
        sets[split] = ([text for text, _ in pairs], np.asarray([label for _, label in pairs], dtype=int))
    if len(sets["ood"][0]) != len(sets["ood_normalised"][0]) or \
            not (sets["ood"][1] == sets["ood_normalised"][1]).all():
        raise SystemExit("ood_set.pkl and ood_set_normalised.pkl do not match: recreate the normalised set")
    return sets


def load_typos(data_dir):
    """{split: (texts, labels)} of the typo test sets that exist (same labels and order as the test set)."""
    sets = {}
    for path in sorted(data_dir.glob("test_typos_*.pkl")):
        with open(path, "rb") as f:
            pairs = pickle.load(f)[0][0]["validation"]
        sets[path.stem.removeprefix("test_")] = ([t for t, _ in pairs], np.asarray([l for _, l in pairs], dtype=int))
    if not sets:
        print("No test_typos_*.pkl files: the typo stress test is skipped "
              "(create them with: python part3/create_datasets.py --emotions --typos)")
    return sets


def save_predictions(output_dir, system, split, member, texts, labels, predictions):
    folder = output_dir / system / split
    folder.mkdir(parents=True, exist_ok=True)
    predictions = np.asarray(predictions, dtype=int)
    data = {str(i): {"sentence": t, "label": int(l), "predicted_label": int(p)}
            for i, (t, l, p) in enumerate(zip(texts, labels, predictions))}
    (folder / f"{member}.json").write_text(json.dumps(data))
    return macro_f1(labels, predictions)


# ---------------------------------------------------------------- Project 1

class TokenIndicator:
    """Same as the Project 1 notebook: 1 for every vocabulary word that occurs in the text."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.size = len(tokenizer.get_vocab())

    def __call__(self, text):
        vector = np.zeros(self.size, dtype=np.float32)
        vector[np.unique(self.tokenizer.encode(text).ids)] = 1.0
        return vector


def project1_tokenizer(pool_texts):
    """Word-level tokenizer of the Project 1 notebook (1,000 tokens, trained on train + validation)."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.normalizers import Lowercase
    from tokenizers.pre_tokenizers import Whitespace
    from tokenizers.trainers import WordLevelTrainer

    tokenizer = Tokenizer(WordLevel(unk_token="??"))
    tokenizer.normalizer = Lowercase()
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.train_from_iterator(pool_texts, trainer=WordLevelTrainer(
        vocab_size=1000, min_frequency=2, special_tokens=["??"]))
    return tokenizer


def project1_ensemble(models, encoder, texts):
    """Majority vote, exactly as in the Project 1 notebook (random tie-breaking with seed 0)."""
    votes = np.vstack([part1.loglin.predict(texts, model, encoder) for model in models]).astype(int)
    tie_rng = np.random.RandomState(0)
    predictions = []
    for example_votes in votes.T:
        labels, counts = np.unique(example_votes, return_counts=True)
        predictions.append(tie_rng.choice(labels[counts == counts.max()]))
    return np.asarray(predictions, dtype=int)


def run_project1(args, pool_texts, test, ood_sets, typo_sets, summary):
    folder = args.part1_results / PROJECT1_SYSTEM / "seed-0"
    paths = [folder / f"fold-{fold}" / "model" for fold in range(5)]
    missing = [str(p) + ".pickle" for p in paths if not p.with_suffix(".pickle").exists()]
    if missing:
        raise SystemExit("Missing Project 1 models:\n" + "\n".join(missing))
    models = [part1.loglin.load(str(p)) for p in paths]
    encoder = TokenIndicator(project1_tokenizer(pool_texts))
    if any(m.coef_.shape[1] != encoder.size for m in models):
        raise SystemExit(f"Project 1: the models expect {models[0].coef_.shape[1]} features, "
                         f"the rebuilt tokenizer gives {encoder.size}")

    # Same order as the notebook: the test votes use the tie-breaking random numbers first
    test_texts, test_labels = test
    test_f1 = macro_f1(test_labels, project1_ensemble(models, encoder, test_texts))
    print(f"Project 1 test macro-F1: {test_f1:.4f} (expected {args.project1_expected_test_f1})")
    if abs(test_f1 - args.project1_expected_test_f1) > 0.0006 and not args.allow_mismatch:
        raise SystemExit("Project 1 does not reproduce its test score, so its predictions are not saved. "
                         "Check the model files and package versions (or use --allow_mismatch).")

    system = "project1_indicator_logistic"
    summary[system] = {"members": 1, "test_macro_f1_expected": args.project1_expected_test_f1}
    for split, (texts, labels) in {"test": test, **ood_sets, **typo_sets}.items():
        f1 = save_predictions(args.output, system, split, "ensemble", texts, labels,
                              project1_ensemble(models, encoder, texts))
        summary[system][f"{split}_macro_f1"] = f1
        print(f"  {split}: macro-F1 {f1:.4f}")


# ---------------------------------------------------------------- Project 2

class CorpusEmbeddings:
    """Same interface as in the Project 2 notebook."""

    def __init__(self, vocab, vectors, pad_token="<pad>", unk_token="<unk>"):
        self.vocab, self.vectors, self.pad_token, self.unk_token = vocab, vectors, pad_token, unk_token


def surface_tokenizer(vocab=None):
    # Project 2: lowercase, punctuation removed, stopwords kept
    return part2.clslib.BasicTokenizer(lowercase=True, remove_punct=True, remove_stopwords=False,
                                       language="english", vocab=vocab)


def read_glove(path, dim, corpus_words, extra_words):
    """One pass over the GloVe file, as load_corpus_embeddings in the Project 2 notebook.

    Corpus words get their rows in file order (this order defines the trained models' embedding rows).
    Extra words (only in the OOD texts) are returned separately, also in file order.
    """
    vocab = part2.clslib.Vocabulary(["<pad>", "<unk>"], default="<unk>")
    vectors = [np.zeros(dim, dtype=np.float32), np.zeros(dim, dtype=np.float32)]
    extra = {}
    with open(path, encoding="utf8") as f:
        for line in f:
            parts = line.rstrip().split()
            if len(parts) != dim + 1:
                continue
            word = parts[0].lower()
            if word in corpus_words and word not in vocab:
                vocab.add(word)
                vectors.append(np.asarray(parts[1:], dtype=np.float32))
            elif word in extra_words and word not in extra:
                extra[word] = np.asarray(parts[1:], dtype=np.float32)
    vectors = np.stack(vectors)
    vectors[vocab.default_index] = vectors[2:].mean(axis=0)
    vocab.freeze()
    return CorpusEmbeddings(vocab, vectors), extra


def with_extra_vectors(model, embeddings, extra):
    """A copy of the vocabulary and the model's embedding table with rows for the extra words.

    The trained rows are unchanged; the new rows are the pretrained GloVe vectors.
    """
    if not extra:
        return embeddings.vocab
    vocab = part2.clslib.Vocabulary(list(embeddings.vocab) + list(extra), default=embeddings.unk_token)
    vocab.freeze()
    old = model.encoder.embedding
    weight = torch.cat([old.weight.detach(), torch.tensor(np.stack(list(extra.values())), dtype=old.weight.dtype)])
    model.encoder.embedding = torch.nn.Embedding.from_pretrained(weight, freeze=True, padding_idx=old.padding_idx)
    return vocab


def run_project2(args, pool_texts, test, ood_sets, typo_sets, summary):
    import pandas as pd

    scores_path = args.part2_dir / args.part2_scores
    if not scores_path.exists():
        raise SystemExit(f"{scores_path} not found (use --part2_scores)")
    rows = pd.read_csv(scores_path)
    rows = rows[rows["system"] == PROJECT2_SYSTEM].sort_values(["seed", "fold"])
    if rows.empty:
        raise SystemExit(f"No {PROJECT2_SYSTEM} models in {scores_path}")
    expected = None
    if (args.part2_dir / args.part2_test_table).exists():
        table = pd.read_csv(args.part2_dir / args.part2_test_table)
        expected = {(int(r.seed), int(r.fold)): float(r.test_macro_f1) for r in table.itertuples()}

    tokens = surface_tokenizer()
    test_texts, test_labels = test
    corpus_words = set()
    for text in pool_texts + test_texts:  # train, devtest and test texts (the Project 2 vocabulary scope)
        corpus_words.update(tokens.tokens(text))
    ood_words = set()
    for texts, _ in ood_sets.values():
        for text in texts:
            ood_words.update(tokens.tokens(text))
    embeddings, extra = read_glove(args.glove, args.glove_dim, corpus_words, ood_words - corpus_words)
    print(f"Project 2 vocabulary: {len(embeddings.vocab)} words; "
          f"{len(ood_words - corpus_words)} OOD-only words, {len(extra)} of them in GloVe")

    def load_member(row):
        path = Path(row.model_path)
        path = path if path.is_absolute() else args.part2_dir / path
        return part2.experiment.load(str(path), embeddings, device="cpu")  # fails if the vocabulary size differs

    def predict(model, vocab, texts):
        return part2.experiment.predict_logprobs(model, surface_tokenizer(vocab), texts, 256, "cpu").argmax(-1)

    # 1. Every model must reproduce its test score before any prediction is saved
    test_scores = []
    for row in rows.itertuples():
        member = f"seed-{int(row.seed)}_fold-{int(row.fold)}"
        test_f1 = macro_f1(test_labels, predict(load_member(row), embeddings.vocab, test_texts))
        reference = expected.get((int(row.seed), int(row.fold))) if expected else None
        print(f"Project 2 {member}: test macro-F1 {test_f1:.4f}"
              + (f" (expected {reference:.4f})" if reference is not None else ""))
        if reference is not None and abs(test_f1 - reference) > 0.002 and not args.allow_mismatch:
            raise SystemExit(f"Project 2 {member} does not reproduce its test score, so no predictions are saved. "
                             "Check the GloVe file, the dataset and package versions (or use --allow_mismatch).")
        test_scores.append(test_f1)
    mean_test = float(np.mean(test_scores))
    print(f"Project 2 mean test macro-F1: {mean_test:.4f} (expected {args.project2_expected_test_f1})")
    if abs(mean_test - args.project2_expected_test_f1) > 0.002 and not args.allow_mismatch:
        raise SystemExit("Project 2 does not reproduce its mean test score, so no predictions are saved "
                         "(or use --allow_mismatch).")

    # 2. Predictions
    systems = {"project2_lstm_bi_l2": False, "project2_lstm_bi_l2_ood_vectors": True}
    for system in systems:
        summary[system] = {"members": len(rows), "test_macro_f1_expected": args.project2_expected_test_f1}
    for row in rows.itertuples():
        member = f"seed-{int(row.seed)}_fold-{int(row.fold)}"
        for system, add_vectors in systems.items():
            model = load_member(row)
            vocab = with_extra_vectors(model, embeddings, extra) if add_vectors else embeddings.vocab
            # Extra vectors change nothing on test; misspelled words stay unknown (no vectors)
            splits = ood_sets if add_vectors else {"test": test, **ood_sets, **typo_sets}
            for split, (texts, labels) in splits.items():
                f1 = save_predictions(args.output, system, split, member, texts, labels, predict(model, vocab, texts))
                summary[system].setdefault(f"{split}_macro_f1_per_member", []).append(f1)
    for system in systems:
        for key in [k for k in summary[system] if k.endswith("_per_member")]:
            summary[system][key.replace("_per_member", "")] = float(np.mean(summary[system][key]))
        print(f"  {system}: " + ", ".join(f"{k} {summary[system][k]:.4f}" for k in summary[system]
                                         if k.endswith("macro_f1")))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--part1_results", type=Path, default=ROOT / "part1" / "results")
    parser.add_argument("--part2_dir", type=Path, default=ROOT / "part2",
                        help="folder the Project 2 notebook ran in (model paths in scores.csv are relative to it)")
    parser.add_argument("--part2_scores", default=None,
                        help="scores.csv of the LSTM experiment, relative to --part2_dir "
                             "(default: the only results/lstm/*/scores.csv)")
    parser.add_argument("--part2_test_table", default="results/tables/best_lstm_test_scores.csv",
                        help="test score of every Project 2 model, relative to --part2_dir")
    parser.add_argument("--glove", type=Path, default=ROOT / "part1" / "glove" / "glove.twitter.27B" /
                        "glove.twitter.27B.50d.txt")
    parser.add_argument("--glove_dim", type=int, default=50)
    parser.add_argument("--data_dir", type=Path, default=ROOT / "part3" / "data" / "emotion")
    parser.add_argument("--output", type=Path, default=ROOT / "part3" / "predictions" / "earlier")
    parser.add_argument("--project1_expected_test_f1", type=float, default=0.8095)
    parser.add_argument("--project2_expected_test_f1", type=float, default=0.8490)
    parser.add_argument("--only", choices=("project1", "project2"))
    parser.add_argument("--allow_mismatch", action="store_true",
                        help="save predictions even if a model does not reproduce its test score")
    args = parser.parse_args()

    if args.only != "project1":
        if args.part2_scores is None:
            found = sorted((args.part2_dir / "results" / "lstm").glob("*/scores.csv"))
            if len(found) != 1:
                raise SystemExit(f"Found {len(found)} results/lstm/*/scores.csv files in {args.part2_dir}: "
                                 "choose one with --part2_scores")
            args.part2_scores = found[0].relative_to(args.part2_dir)
        if not args.glove.exists():
            raise SystemExit(f"{args.glove} not found (use --glove)")

    ood_sets = load_ood(args.data_dir)
    typo_sets = load_typos(args.data_dir)
    pool_texts, test_texts, test_labels = load_emotion()
    test = (test_texts, test_labels)
    for split, (texts, labels) in typo_sets.items():
        if len(texts) != len(test_texts) or not (labels == test_labels).all():
            raise SystemExit(f"test_{split}.pkl does not match the test set: recreate it with --typos")
    args.output.mkdir(parents=True, exist_ok=True)
    summary_path = args.output / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    if args.only != "project2":
        run_project1(args, pool_texts, test, ood_sets, typo_sets, summary)
    if args.only != "project1":
        run_project2(args, pool_texts, test, ood_sets, typo_sets, summary)
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"Saved predictions and {summary_path}")


if __name__ == "__main__":
    main()

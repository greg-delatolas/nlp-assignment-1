"""0-shot classification with OpenJev, an NLI cross-encoder (https://huggingface.co/AlexWortega/openjev).

OpenJev does not generate text. It reads a premise and a hypothesis and predicts contradiction,
entailment or neutral. For every text (the premise) we score one hypothesis per class and predict the
class with the highest P(entailment), so every text gets a valid label (nothing can be unparseable).

The hypotheses use the authors' own template for choosing between options (code/openjev_decide.py in
the model repository). Only weights are loaded from that repository; none of its code is run.
The output files have the same layout as generate.py, plus the probabilities of every class.
"""
import argparse
import json
import os
import pickle

import torch
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

if __package__:
    from .model_names import prediction_label
else:
    from model_names import prediction_label

REPO = "AlexWortega/openjev"
REVISION = "a20448012c213128955ca0c693e7c943865cab77"  # pinned so that every run uses the same weights
EMOTION_CLASSES = ["sadness", "joy", "love", "anger", "fear", "surprise"]  # dair-ai/emotion label order
QUESTION = "Which emotion does the text express?"
HYPOTHESIS = 'The answer to "{question}" is {label}: {label}'
MAX_LENGTH = 4096  # the authors' limit


class OpenJevClassifier:
    def __init__(self, model_name: str, device: str = "cuda", batch_size: int = 128):
        if not model_name.startswith(REPO + "/"):
            raise ValueError(f"Expected {REPO}/<checkpoint>, e.g. {REPO}/qwen3.5-4b-nli-v5, got {model_name!r}")
        source = {"subfolder": model_name[len(REPO) + 1:], "revision": REVISION}

        self.device = device
        self.batch_size = batch_size  # (text, hypothesis) pairs; halved on CUDA out-of-memory
        self.tokenizer = AutoTokenizer.from_pretrained(REPO, **source)
        self.tokenizer.padding_side = "right"  # as in training; generate.py pads on the left
        self.model, loading_info = AutoModelForSequenceClassification.from_pretrained(
            REPO, dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            output_loading_info=True, **source,
        )
        # A missing classification head would be randomly initialised and give meaningless predictions
        missing_head = [key for key in loading_info["missing_keys"] if "score" in key]
        if missing_head:
            raise RuntimeError(f"The classification head was not loaded: {missing_head}")
        self.model.to(device).eval()

        config = self.model.config
        self.template = config.nli_template
        self.entailment_id = config.label2id["entailment"]
        # The model finds the last real token of each row by looking for this padding token
        if config.get_text_config().pad_token_id != self.tokenizer.pad_token_id:
            raise RuntimeError("The model and the tokenizer use different padding tokens")

    @torch.inference_mode()
    def _entailment_batch(self, pairs: list) -> list:
        texts = [self.template.format(premise=p.strip(), hypothesis=h.strip()) for p, h in pairs]
        inputs = self.tokenizer(texts, truncation=True, max_length=MAX_LENGTH, padding=True, return_tensors="pt")
        logits = self.model(
            input_ids=inputs["input_ids"].to(self.device),
            attention_mask=inputs["attention_mask"].to(self.device),
        ).logits
        # double: probabilities very close to 1 would otherwise round to the same value
        return logits.double().softmax(-1)[:, self.entailment_id].tolist()

    def entailment(self, pairs: list, desc: str) -> list:
        """P(entailment) for every (premise, hypothesis) pair, in the original order."""
        # Longest first: less padding, and an out-of-memory error shows up immediately
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]), reverse=True)
        results = [0.0] * len(pairs)
        start = 0
        with tqdm(total=len(order), desc=desc) as pbar:
            while start < len(order):
                batch = order[start : start + self.batch_size]
                try:
                    scores = self._entailment_batch([pairs[i] for i in batch])
                except torch.cuda.OutOfMemoryError:
                    if self.batch_size == 1:
                        raise
                    torch.cuda.empty_cache()
                    self.batch_size //= 2
                    print(f"CUDA out of memory: retrying with batch size {self.batch_size}")
                    continue
                for i, score in zip(batch, scores):
                    results[i] = score
                start += len(batch)
                pbar.update(len(batch))
        return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default=f"{REPO}/qwen3.5-4b-nli-v5")
    parser.add_argument("--input_path", required=True, help="Cross-validation pickle from create_datasets.py --emotions")
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch_size", type=int, default=128, help="Number of (text, hypothesis) pairs per batch")
    args = parser.parse_args()

    with open(args.input_path, "rb") as f:
        folds = pickle.load(f)[0]

    classifier = OpenJevClassifier(args.model_name, args.device, args.batch_size)

    # Stop early if the model, label order or padding is wrong. The pairs have different lengths on
    # purpose, so that one of them is padded.
    good, bad = classifier.entailment([
        ("A man is playing a guitar on a stage in front of a large crowd.", "Someone is making music."),
        ("A man is asleep.", "The man is running a marathon."),
    ], desc="sanity check")
    print(f"Sanity check, P(entailment): {good:.3f} (should be high), {bad:.3f} (should be low)")
    if not good > 0.5 > bad:
        raise RuntimeError("The sanity check failed: do not use these predictions")

    hypotheses = [HYPOTHESIS.format(question=QUESTION, label=name) for name in EMOTION_CLASSES]
    print("Hypotheses:", *hypotheses, sep="\n  ")
    os.makedirs(args.output_path, exist_ok=True)

    k = len(hypotheses)
    for fold, data in folds.items():
        examples = list(data["validation"])
        pairs = [(text, hypothesis) for text, _ in examples for hypothesis in hypotheses]
        scores = classifier.entailment(pairs, desc=f"fold {fold} ({k} hypotheses per text)")

        predictions = {}
        for i, (text, label) in enumerate(examples):
            entailment = scores[i * k : (i + 1) * k]
            predicted = max(range(k), key=entailment.__getitem__)
            total = max(sum(entailment), 1e-12)
            predictions[str(i)] = {
                "sentence": text,
                "generated_string": EMOTION_CLASSES[predicted],  # not generated: the chosen class name
                "predicted_label": predicted,
                "first_pass_string": EMOTION_CLASSES[predicted],
                "first_pass_label": predicted,
                "label": label,
                "entailment": dict(zip(EMOTION_CLASSES, entailment)),
                "probabilities": {name: p / total for name, p in zip(EMOTION_CLASSES, entailment)},
            }

        output_file = os.path.join(args.output_path, f"{prediction_label(args.model_name)}_0-shot_{fold}.json")
        with open(output_file, "w") as f:
            json.dump(predictions, f, indent=4)
        print(f"Saved predictions to {output_file}")

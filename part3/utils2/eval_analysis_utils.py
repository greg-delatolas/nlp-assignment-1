import os
import json
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from datasets import load_dataset

if __package__:
    from .model_names import prediction_label
else:
    from model_names import prediction_label


def evaluate_predictions(output_path, model_name, instruction_type, print_results=True, labels=None, *, use_adapter=False):
    """A function that processes the predictions given the path you have used to save 
    the predictions and the model name and instruction type you have used,
    and returns the classification scores for each assessed fold.
    labels: optional list of valid label ids (e.g. list(range(6))) to macro-average over,
    so unparseable predictions (-1) count as errors but not as an extra class.
    Set use_adapter=True to evaluate predictions generated with --adapter_path."""
    run_name = f"{prediction_label(model_name, use_adapter=use_adapter)}_{instruction_type}"
    dict_performance = {}
    for filename in os.listdir(output_path):
        stem, extension = os.path.splitext(filename)
        run, _, fold = stem.rpartition("_")
        if extension != ".json" or run != run_name:
            continue
        with open(os.path.join(output_path, filename)) as file:
            predictions = json.load(file)

        preds = []
        gold = []
        for v in predictions.values():
            preds.append(v["predicted_label"])
            gold.append(v["label"])

        dict_performance[fold] = {
            "accuracy": accuracy_score(gold, preds),
            "precision": precision_score(gold, preds, average="macro", labels=labels, zero_division=0),
            "recall": recall_score(gold, preds, average="macro", labels=labels, zero_division=0),
            "f1": f1_score(gold, preds, average="macro", labels=labels, zero_division=0)
        }
    
    if print_results:
        for fold, result in dict_performance.items():
            print(f"Fold {fold}:")
            print(f"Accuracy: {result['accuracy']}")
            print(f"Precision: {result['precision']}")
            print(f"Recall: {result['recall']}")
            print(f"F1: {result['f1']}")
            print("--------------------------------")
        
    return dict_performance


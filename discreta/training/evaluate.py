"""Evaluate a fixed deployment bundle in source order and export CRF-compatible files."""

import json
import math
from pathlib import Path

import torch

from analyse.metriques import scores_par_langue
from discreta import donnees
from discreta.data.labels import encode_labels
from discreta.inference import DEFAULT_MODEL_DIR, load_predictor
from .prepare import check_sources


def predict_partition(predictor, examples, batch_size):
    """Use the shared loader's prepared tokens directly, including unknown words."""
    predictions = []
    for start in range(0, len(examples), batch_size):
        batch = examples[start:start + batch_size]
        predictions.extend(predictor.predict_batch([row["tokens"] for row in batch]))
    return predictions


def save_results(output: Path, prefix: str, examples, predictions, scores):
    """Write one French-contract JSONL record per source sentence, plus shared scores."""
    lines = output / f"{prefix}_predictions.jsonl"
    metrics = output / f"{prefix}_scores.json"
    for row, pred in zip(examples, predictions, strict=True):
        if not len(row["tokens"]) == len(row["tags"]) == len(pred):
            raise ValueError("Prediction length mismatch")
        encode_labels(pred)
    output.mkdir(parents=True, exist_ok=True)
    with lines.open("w", encoding="utf-8", newline="\n") as stream:
        for row, pred in zip(examples, predictions, strict=True):
            record = {key: row[key] for key in ("langue", "indice", "tokens", "tags")}
            stream.write(json.dumps({**record, "pred": pred}, ensure_ascii=False) + "\n")
    metrics.write_text(json.dumps(scores, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def evaluate(directory=DEFAULT_MODEL_DIR, output=donnees.RACINE / "resultats" / "bilstm"):
    """Require validation reproduction before evaluating either held-out partition."""
    meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    manifest = json.loads((directory / "vocabulary.metadata.json").read_text(encoding="utf-8"))
    check_sources(manifest, *donnees.PARTITIONS)
    predictor = load_predictor(directory)
    if meta["training_config"]["repair_bio"] or predictor.vocabulary.fingerprint != manifest["fingerprint"]:
        raise ValueError("Unexpected scoring protocol or vocabulary")
    for split in ("val", "test", "maroc"):
        examples = donnees.charger_partition(split)
        if len(examples) != sum(manifest["sentences"][split].values()):
            raise ValueError(f"Unexpected sentence count for {split}")
        predictions = predict_partition(predictor, examples, meta["training_config"]["batch_size"])
        scores = scores_par_langue(examples, predictions, reparer=False)
        f1 = scores["total"]["micro"]["f1"]
        # One unit of the shared evaluator's four-decimal output allows for CPU/GPU rounding.
        if split == "val" and not math.isclose(f1, meta["val_micro_f1"], rel_tol=0, abs_tol=0.0001):
            raise ValueError(f"Validation micro F1 mismatch: {f1} vs {meta['val_micro_f1']}")
        save_results(output, f"{meta['source_run']}_{split}", examples, predictions, scores)
        print(split, len(examples), donnees.LANGUES, f1, flush=True)
        del examples, predictions


if __name__ == "__main__":
    torch.set_num_threads(min(4, torch.get_num_threads()))
    evaluate()

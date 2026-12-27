"""Export the validation-selected random BiLSTM from a recovered Colab pair."""

import argparse
import json
from pathlib import Path

import torch

from discreta.data.vocabulary import Vocabulary
from discreta.inference import DEFAULT_MODEL_DIR, file_sha256, load_predictor
from .curves import _check_pair, _read_run, _summarize
from .trainer import _read_checkpoint


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_experiment(root: Path, vocabulary: Vocabulary):
    """Check both runs before selection. No held-out predictions are involved."""
    checksums = _json(root / "sha256.json")
    names = ("random_d03", "random_d05")
    expected = {"environment.json", "benchmark.json", "vocabulary.metadata.json",
                "comparison/summary.json", "comparison/learning_curves.png"}
    expected.update(f"{name}/{file}" for name in names for file in ("history.json", "best.pt"))
    if set(checksums) != expected:
        raise ValueError("Unexpected experiment checksum manifest")
    for file, digest in checksums.items():
        if file_sha256(root / file) != digest:
            raise ValueError(f"Experiment checksum mismatch for {file}")

    env = _json(root / "environment.json")
    data = _json(root / "vocabulary.metadata.json")
    if not (env["vocabulary_fingerprint"] == data["fingerprint"] == vocabulary.fingerprint):
        raise ValueError("Experiment vocabulary fingerprint mismatch")
    runs = [_read_run(root / name) for name in names]
    _check_pair(*runs)
    if [_summarize(r) for r in runs] != _json(root / "comparison/summary.json")["runs"]:
        raise ValueError("Comparison disagrees with histories")
    for name, run, dropout in zip(names, runs, (0.3, 0.5), strict=True):
        state = _read_checkpoint(root / name / "best.pt", vocabulary)
        best = run["history"][run["best_epoch"] - 1]
        if (run["training_config"] != env["settings"] or run["model_config"]["dropout"] != dropout
                or state["epoch"] != best["epoch"] or state["val_micro_f1"] != best["val_micro_f1"]
                or any(state[k] != run[k] for k in run.keys() - {"history", "best_epoch"})):
            raise ValueError(f"Inconsistent checkpoint or history for {name}")
        del state
    selected = max(runs, key=lambda run: _summarize(run)["at_best_epoch"]["val_micro_f1"])
    return names[runs.index(selected)], selected, env


def export_selected(root: Path, directory: Path = DEFAULT_MODEL_DIR):
    """Keep the existing vocabulary in place. Never replace a previous export."""
    vocab = Vocabulary.load(directory / "vocabulary.json")
    name, run, env = verify_experiment(root, vocab)
    checkpoint = root / name / "best.pt"
    state = _read_checkpoint(checkpoint, vocab)
    for file in ("weights.pt", "metadata.json", "config.json"):
        if (directory / file).exists():
            raise FileExistsError(directory / file)
    weights = directory / "weights.pt"
    torch.save(state["model_state"], weights)
    metadata = {
        **{k: v for k, v in state.items() if k != "model_state"},
        "best_epoch": run["best_epoch"],
        "validation_scores": run["history"][run["best_epoch"] - 1]["scores"],
        "source_experiment": root.name,
        "source_run": name,
        "source_commit": env["commit"],
        "checkpoint_sha256": file_sha256(checkpoint),
        "weights_sha256": file_sha256(weights),
        "preprocessing": "Normalized tokens from normaliser_token in source order. Raw IOB2 output.",
    }
    for file, content in (("config.json", state["model_config"]), ("metadata.json", metadata)):
        (directory / file).write_text(
            json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    predictor = load_predictor(directory)
    if any(not torch.equal(t, state["model_state"][k]) for k, t in predictor.model.state_dict().items()):
        raise ValueError("Exported tensors differ from the checkpoint")
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    args = parser.parse_args()
    selected = export_selected(args.experiment)
    print(selected["source_run"], selected["best_epoch"], selected["weights_sha256"])

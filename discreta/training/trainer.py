"""Reproducible model initialization, validation-only selection and restoration."""

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from discreta.data.dataloaders import (
    DataLoaderConfig, build_dataloader, validate_vocabulary_compatibility,
)
from discreta.data.dataset import NERDataset
from discreta.data.labels import LABEL_TO_ID
from discreta.data.vocabulary import Vocabulary
from discreta.models import BiLSTMConfig, BiLSTMNER
from .config import TrainingConfig, validate_device
from .epochs import train_epoch, validate


def require_evaluator():
    """Keep preparation and standalone loss checks usable without seqeval."""
    try:
        from analyse.metriques import scores_par_langue
    except ModuleNotFoundError as error:
        raise RuntimeError(
            f"Missing {error.name!r}. Validation F1 requires the shared seqeval "
            "evaluator and its dependencies from requirements-dev.txt."
        ) from error
    return scores_par_langue


@dataclass
class TrainingResult:
    model: BiLSTMNER
    history: list[dict]
    best_epoch: int
    checkpoint: Path


def _read_checkpoint(path, vocabulary):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["format_version"] != 1 or state["label_to_id"] != dict(LABEL_TO_ID):
        raise ValueError("Incompatible checkpoint format or BIO labels")
    if state["vocabulary_fingerprint"] != vocabulary.fingerprint:
        raise ValueError("Checkpoint vocabulary fingerprint mismatch")
    return state


def load_best_checkpoint(
    path: str | Path, vocabulary: Vocabulary, *, device: str = "cpu",
) -> BiLSTMNER:
    """Load weights via CPU, independent of the original training device."""
    validate_device(device)
    state = _read_checkpoint(path, vocabulary)
    model = BiLSTMNER(BiLSTMConfig(**state["model_config"]), vocabulary)
    model.load_state_dict(state["model_state"])
    model.embedding.weight.requires_grad_(not state["freeze"])
    return model.to(device).eval()


def _run_controls(model, train_dataset, val_dataset):
    """Record the starting weights and ordered examples without consuming the samplers."""
    weights = hashlib.sha256()
    for parameter in model.parameters():
        weights.update(parameter.detach().cpu().contiguous().numpy())
    partitions = {}
    for dataset in (train_dataset, val_dataset):
        digest = hashlib.sha256()
        for row in dataset:
            fields = [row[k] for k in ("id", "lang", "tokens", "tags")]
            digest.update(json.dumps(fields, ensure_ascii=False).encode("utf-8"))
        partitions[dataset.split] = digest.hexdigest()
    controls = {
        "initial_weights_sha256": weights.hexdigest(),
        "partitions_sha256": partitions,
        "torch_version": str(torch.__version__),
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
    }
    if model.embedding.weight.is_cuda:
        controls.update(gpu=torch.cuda.get_device_name(model.embedding.weight.device),
                        cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
    return controls


def fit(
    model_config: BiLSTMConfig,
    vocabulary: Vocabulary,
    train_dataset: NERDataset,
    val_dataset: NERDataset,
    *,
    output_dir: str | Path,
    config: TrainingConfig = TrainingConfig(),
    pretrained_weights: torch.Tensor | None = None,
    pretrained_vocabulary_fingerprint: str | None = None,
    freeze: bool = False,
) -> TrainingResult:
    """Fit a fresh model and return the earliest best validation micro-F1 epoch.

    Use a new output directory per experiment. Pass the same pretrained arguments
    as BiLSTMNER. Only the training and validation partitions are accepted.
    """
    validate_vocabulary_compatibility(train_dataset, val_dataset)
    if train_dataset.vocabulary_fingerprint != vocabulary.fingerprint:
        raise ValueError("Training vocabulary fingerprint differs from the supplied vocabulary")
    evaluate = require_evaluator()
    loader_config = DataLoaderConfig(batch_size=config.batch_size, seed=config.seed)
    train = build_dataloader(train_dataset, "train", loader_config)
    val = build_dataloader(val_dataset, "val", loader_config)
    torch.manual_seed(config.seed)
    model = BiLSTMNER(
        model_config, vocabulary, pretrained_weights=pretrained_weights,
        pretrained_vocabulary_fingerprint=pretrained_vocabulary_fingerprint, freeze=freeze,
    ).to(config.device)
    optimizer = torch.optim.Adam(
        (p for p in model.parameters() if p.requires_grad), lr=config.learning_rate
    )
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=False)
    checkpoint = directory / "best.pt"
    metadata = {
        "format_version": 1,
        "model_config": model_config.to_dict(),
        "training_config": asdict(config),
        "optimizer": "Adam",
        "vocabulary_fingerprint": vocabulary.fingerprint,
        "label_to_id": dict(LABEL_TO_ID),
        "pretrained": pretrained_weights is not None,
        "freeze": freeze,
        "selection_metric": "val_micro_f1",
        "controls": _run_controls(model, train_dataset, val_dataset),
    }
    history = []
    best_f1, best_epoch = -math.inf, 0
    for epoch in range(1, config.max_epochs + 1):
        start = time.perf_counter()
        train_loss = train_epoch(model, train, optimizer, max_grad_norm=config.max_grad_norm)
        validation = validate(model, val)
        scores = evaluate(
            validation.examples, validation.predictions, reparer=config.repair_bio
        )
        total = scores["total"]
        micro = total["micro"]
        # seqeval can return a NumPy scalar, which weights_only cannot reload.
        f1 = float(micro["f1"])
        if not math.isfinite(f1) or not 0 <= f1 <= 1:
            raise ValueError("Invalid validation micro F1")
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": validation.loss,
            "val_precision": micro["precision"],
            "val_recall": micro["recall"],
            "val_micro_f1": f1,
            "val_macro_f1": total["macro_f1"],
            "val_per_recall": total["par_type"].get("PER", {}).get("recall"),
            "scores": scores,
            "duration_seconds": time.perf_counter() - start,
        })
        if f1 > best_f1:
            best_f1, best_epoch = f1, epoch
            state = {
                **metadata, "epoch": epoch, "val_micro_f1": f1,
                "model_state": {k: v.cpu() for k, v in model.state_dict().items()},
            }
            # An interrupted write must leave the previous best checkpoint intact.
            temporary = directory / "best.pt.tmp"
            torch.save(state, temporary)
            temporary.replace(checkpoint)
            del state
        summary = {**metadata, "best_epoch": best_epoch, "history": history}
        pending = directory / "history.json.tmp"
        pending.write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        pending.replace(directory / "history.json")
        if config.patience is not None and epoch - best_epoch >= config.patience:
            break

    model.load_state_dict(_read_checkpoint(checkpoint, vocabulary)["model_state"])
    optimizer.zero_grad(set_to_none=True)
    return TrainingResult(model.eval(), history, best_epoch, checkpoint)

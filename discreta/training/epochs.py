"""Token-weighted CPU or CUDA epochs and unpadded validation predictions."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.data import DataLoader, SequentialSampler

from discreta.data.labels import LABEL_PAD_ID, decode_labels
from discreta.models import BiLSTMNER


@dataclass
class ValidationResult:
    loss: float
    examples: list[dict]
    predictions: list[list[str]]


def _check_loader(model: BiLSTMNER, loader: DataLoader, split: str) -> None:
    if loader.dataset.split != split:
        raise ValueError(f"Expected {split} loader, got {loader.dataset.split}")
    if loader.dataset.vocabulary_fingerprint != model.vocabulary_fingerprint:
        raise ValueError(f"Incompatible vocabulary fingerprint for {split}")
    if split == "val" and (loader.drop_last or not isinstance(loader.sampler, SequentialSampler)):
        raise ValueError("Validation requires every sentence in source order")


def _forward_loss(model, batch, criterion):
    device = model.embedding.weight.device
    # Count on the host. Packed lengths and the decoding mask stay on CPU.
    count = int((batch["label_ids"] != LABEL_PAD_ID).sum())
    if count == 0:
        raise ValueError("Batch contains no valid labels")
    logits = model(batch["input_ids"].to(device), batch["lengths"])
    labels = batch["label_ids"].to(device)
    # CrossEntropyLoss expects the class dimension second. Sum before weighting
    # so short sentences and a small final batch contribute their true counts.
    loss = criterion(logits.transpose(1, 2), labels)
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite cross-entropy loss")
    return logits, loss, count


def train_epoch(
    model: BiLSTMNER,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    *,
    max_grad_norm: float | None = None,
) -> float:
    """Train one epoch and return mean cross-entropy per non-padding token."""
    _check_loader(model, loader, "train")
    model.train()
    criterion = nn.CrossEntropyLoss(ignore_index=LABEL_PAD_ID, reduction="sum")
    total_loss, tokens = 0.0, 0
    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        _, loss, count = _forward_loss(model, batch, criterion)
        (loss / count).backward()
        if max_grad_norm is not None:
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm, error_if_nonfinite=True)
        else:
            for name, parameter in model.named_parameters():
                if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                    raise FloatingPointError(f"Non-finite gradient for {name}")
        optimizer.step()
        total_loss += loss.item()
        tokens += count
    if not tokens:
        raise ValueError("Empty training epoch")
    return total_loss / tokens


@torch.no_grad()
def validate(model: BiLSTMNER, loader: DataLoader) -> ValidationResult:
    """Run only validation. Keep one ordered sequence per sentence for seqeval."""
    _check_loader(model, loader, "val")
    model.eval()
    criterion = nn.CrossEntropyLoss(ignore_index=LABEL_PAD_ID, reduction="sum")
    total_loss, tokens = 0.0, 0
    examples, predictions = [], []
    for batch in loader:
        logits, loss, count = _forward_loss(model, batch, criterion)
        total_loss += loss.item()
        tokens += count
        for i, row in enumerate(logits.argmax(dim=-1).cpu()):
            pred = decode_labels(row[batch["mask"][i]].tolist())
            tags = batch["tags"][i]
            if len(pred) != len(tags):
                raise ValueError("Prediction and gold token counts differ")
            examples.append({
                "id": batch["ids"][i], "langue": batch["langs"][i],
                "tokens": batch["tokens"][i], "tags": tags,
            })
            predictions.append(pred)
    if not tokens:
        raise ValueError("Empty validation epoch")
    return ValidationResult(total_loss / tokens, examples, predictions)

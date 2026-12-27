"""Batch unpadded NERDataset samples without changing their order."""

from collections.abc import Iterable, Mapping

import torch
from torch.nn.utils.rnn import pad_sequence

from .labels import LABEL_PAD_ID, NUM_CLASSES
from .vocabulary import PAD_ID


_REQUIRED_FIELDS = ("id", "lang", "split", "tokens", "tags", "input_ids", "label_ids", "length")


def _validate_sample(sample: Mapping, row: int) -> None:
    """Check the encoded sample contract. NERDataset owns annotation policy."""
    if not isinstance(sample, Mapping):
        raise TypeError(f"Sample {row} must be a mapping")
    for field in _REQUIRED_FIELDS:
        if field not in sample:
            raise ValueError(f"Sample {row} missing required field {field!r}")

    for field in ("id", "lang", "split"):
        if not isinstance(sample[field], str) or not sample[field]:
            raise ValueError(f"Sample {row} {field} must be a non-empty string")
    length = sample["length"]
    if type(length) is not int or length <= 0:
        raise ValueError(f"Sample {row} length must be a positive integer")

    for field in ("input_ids", "label_ids"):
        tensor = sample[field]
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.long:
            raise TypeError(f"Sample {row} {field} must be a torch.long tensor")
        if tensor.device.type != "cpu" or tensor.layout != torch.strided or tensor.ndim != 1:
            raise ValueError(f"Sample {row} {field} must be a dense 1D CPU tensor")
        if tensor.numel() != length:
            raise ValueError(
                f"Sample {row} {field} has {tensor.numel()} entries, expected length {length}"
            )

    for field in ("tokens", "tags"):
        values = sample[field]
        if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
            raise TypeError(f"Sample {row} {field} must be a list of strings")
        if len(values) != length:
            raise ValueError(
                f"Sample {row} {field} has {len(values)} entries, expected length {length}"
            )

    inputs, labels = sample["input_ids"], sample["label_ids"]
    if ((inputs < 0) | (inputs == PAD_ID)).any():
        raise ValueError(f"Sample {row} input_ids contains a negative ID or padding")
    if ((labels < 0) | (labels >= NUM_CLASSES)).any():
        raise ValueError(f"Sample {row} label_ids must be in 0..{NUM_CLASSES - 1} without padding")


def collate_ner_batch(samples: Iterable[Mapping]) -> dict:
    """Right-pad one partition to its batch maximum, preserving unpadded metadata.

    The boolean mask selects real tokens, including unknown words and O labels.
    CPU lengths remain in sample order for packing with enforce_sorted=False.
    """
    samples = list(samples)
    if not samples:
        raise ValueError("Cannot collate an empty batch")
    for row, sample in enumerate(samples):
        _validate_sample(sample, row)
        if sample["split"] != samples[0]["split"]:
            raise ValueError(f"Sample {row} has a different split from sample 0")

    lengths = torch.tensor([s["length"] for s in samples], dtype=torch.long, device="cpu")
    input_ids = pad_sequence(
        [s["input_ids"] for s in samples],
        batch_first=True,
        padding_value=PAD_ID,
        padding_side="right",
    )
    label_ids = pad_sequence(
        [s["label_ids"] for s in samples],
        batch_first=True,
        padding_value=LABEL_PAD_ID,
        padding_side="right",
    )
    positions = torch.arange(input_ids.size(1), device="cpu")
    return {
        "ids": [s["id"] for s in samples],
        "langs": [s["lang"] for s in samples],
        "splits": [s["split"] for s in samples],
        "tokens": [s["tokens"].copy() for s in samples],
        "tags": [s["tags"].copy() for s in samples],
        "input_ids": input_ids,
        "label_ids": label_ids,
        "lengths": lengths,
        "mask": positions < lengths.unsqueeze(1),
    }

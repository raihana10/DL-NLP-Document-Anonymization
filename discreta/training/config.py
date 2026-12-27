"""Training settings, separate from the model architecture."""

import math
from dataclasses import dataclass

import torch


def validate_device(device: str) -> None:
    """Fail explicitly rather than silently running a requested GPU job on CPU."""
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be 'cpu' or 'cuda'")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA device requested but CUDA is unavailable")


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    """Set patience or max_grad_norm to None to disable that feature.

    Patience counts consecutive epochs without a strictly higher validation
    micro F1. Raw predictions match the original CRF scoring protocol.
    """

    batch_size: int = 32
    learning_rate: float = 0.001
    max_epochs: int = 10
    seed: int = 42
    device: str = "cpu"
    max_grad_norm: float | None = None
    patience: int | None = 3
    repair_bio: bool = False

    def __post_init__(self) -> None:
        for name in ("batch_size", "max_epochs", "patience"):
            value = getattr(self, name)
            if name == "patience" and value is None:
                continue
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("learning_rate", "max_grad_norm"):
            value = getattr(self, name)
            if name == "max_grad_norm" and value is None:
                continue
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a finite positive number")
        if type(self.seed) is not int or not 0 <= self.seed < 2**64:
            raise ValueError("seed must be an unsigned 64-bit integer")
        validate_device(self.device)
        if not isinstance(self.repair_bio, bool):
            raise TypeError("repair_bio must be a boolean")

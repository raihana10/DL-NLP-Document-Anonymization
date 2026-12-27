"""Training for the shared bilingual model. See python -m discreta.training --help."""

from .config import TrainingConfig
from .epochs import ValidationResult, train_epoch, validate
from .trainer import TrainingResult, fit, load_best_checkpoint

__all__ = [
    "TrainingConfig", "TrainingResult", "ValidationResult",
    "fit", "load_best_checkpoint", "train_epoch", "validate",
]

"""WikiNEuRal BIO labels shared by the French and English model."""

from collections.abc import Iterable
from types import MappingProxyType


LABEL_TO_ID = MappingProxyType({
    "O": 0,
    "B-PER": 1,
    "I-PER": 2,
    "B-ORG": 3,
    "I-ORG": 4,
    "B-LOC": 5,
    "I-LOC": 6,
    "B-MISC": 7,
    "I-MISC": 8,
})
ID_TO_LABEL = MappingProxyType({index: label for label, index in LABEL_TO_ID.items()})
NUM_CLASSES = len(LABEL_TO_ID)
LABEL_PAD_ID = -100  # Ignored loss target, never a model class.


def encode_labels(labels: Iterable[str]) -> list[int]:
    """Encode labels in order without validating or repairing BIO transitions."""
    ids = []
    for position, label in enumerate(labels):
        if not isinstance(label, str) or label not in LABEL_TO_ID:
            raise ValueError(f"Unknown BIO label at position {position}: {label!r}")
        ids.append(LABEL_TO_ID[label])
    return ids


def decode_labels(ids: Iterable[int]) -> list[str]:
    """Decode model class IDs in order. Callers must remove padding first."""
    labels = []
    for position, index in enumerate(ids):
        # Python otherwise treats True and False as integer keys 1 and 0.
        if type(index) is not int or index not in ID_TO_LABEL:
            raise ValueError(
                f"Invalid BIO class ID at position {position}: {index!r}. "
                f"Expected an integer from 0 to {NUM_CLASSES - 1}."
            )
        labels.append(ID_TO_LABEL[index])
    return labels

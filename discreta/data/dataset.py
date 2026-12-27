"""Validated, unpadded sentence samples for bilingual NER."""

from collections.abc import Iterable, Mapping
from typing import NamedTuple

import torch
from torch.utils.data import Dataset

from .labels import encode_labels
from .partitions import SUPPORTED_SPLITS
from .vocabulary import PAD_TOKEN, UNK_TOKEN, Vocabulary


def _validate_bio_transitions(tags: list[str], record_id: str) -> None:
    """Check IOB2 transitions after label membership has been verified."""
    for i, tag in enumerate(tags):
        if tag.startswith("I-"):
            previous = tags[i - 1] if i else None
            if previous not in ("B-" + tag[2:], tag):
                raise ValueError(
                    f"Record {record_id!r} tags[{i}]: invalid IOB2 transition "
                    f"from {previous or 'sentence start'} to {tag}"
                )


def validate_sentence_record(record: Mapping, *, strict_bio: bool = False) -> list[int]:
    """Validate one record and return its label IDs without changing annotations.

    Use strict mode for the shared loader's repaired records. The default
    preserves recognized but irregular transitions for unprocessed inputs.
    """
    if not isinstance(strict_bio, bool):
        raise TypeError("strict_bio must be a boolean")
    if not isinstance(record, Mapping):
        raise ValueError("Sentence record must be a mapping")

    record_id = record.get("id")
    if not isinstance(record_id, str) or not record_id.strip():
        raise ValueError(f"Record id must be a non-empty string, got {record_id!r}")
    for field in ("lang", "split", "tokens", "tags"):
        if field not in record:
            raise ValueError(f"Record {record_id!r} missing required field {field!r}")
    if not isinstance(record["lang"], str) or record["lang"] not in ("fr", "en"):
        raise ValueError(f"Record {record_id!r} has unsupported lang {record['lang']!r}")
    if not isinstance(record["split"], str) or record["split"] not in SUPPORTED_SPLITS:
        raise ValueError(f"Record {record_id!r} has unsupported split {record['split']!r}")

    tokens, tags = record["tokens"], record["tags"]
    if not isinstance(tokens, list) or not tokens:
        raise ValueError(f"Record {record_id!r} tokens must be a non-empty list")
    if not isinstance(tags, list):
        raise ValueError(f"Record {record_id!r} tags must be a list")
    if len(tokens) != len(tags):
        raise ValueError(f"Record {record_id!r} has {len(tokens)} tokens and {len(tags)} tags")
    for i, token in enumerate(tokens):
        if not isinstance(token, str) or not token.strip():
            raise ValueError(f"Record {record_id!r} tokens[{i}] must be a non-empty string")
        if token in (PAD_TOKEN, UNK_TOKEN):
            raise ValueError(f"Record {record_id!r} tokens[{i}] uses reserved token {token!r}")

    try:
        label_ids = encode_labels(tags)
    except ValueError as error:
        raise ValueError(f"Record {record_id!r} tags: {error}") from error
    if strict_bio:
        _validate_bio_transitions(tags, record_id)
    return label_ids


class _Sentence(NamedTuple):
    id: str
    lang: str
    split: str
    tokens: tuple[str, ...]
    tags: tuple[str, ...]
    input_ids: torch.Tensor
    label_ids: torch.Tensor


class NERDataset(Dataset):
    """One partition in source order, using a shared training-built vocabulary.

    Pre-encoding costs memory for two CPU int64 values per token plus tensors,
    strings and metadata. It avoids repeated encoding and retaining the vocabulary
    when pickling the dataset. Each read copies one sentence to isolate mutations.
    """

    def __init__(
        self, records: Iterable[Mapping], vocab: Vocabulary, *, strict_bio: bool = False
    ):
        if not isinstance(vocab, Vocabulary):
            raise TypeError("vocab must be a training-built Vocabulary instance")
        self._vocabulary_fingerprint = vocab.fingerprint
        self._sentences: list[_Sentence] = []
        seen_ids = set()
        split = None
        for position, record in enumerate(records):
            try:
                label_ids = validate_sentence_record(record, strict_bio=strict_bio)
            except ValueError as error:
                raise ValueError(f"At index {position}: {error}") from error
            record_id = record["id"]
            if record_id in seen_ids:
                raise ValueError(f"At index {position}: duplicate record id {record_id!r}")
            seen_ids.add(record_id)
            if split is None:
                split = record["split"]
            elif record["split"] != split:
                raise ValueError(
                    f"Record {record_id!r} has split {record['split']!r}, expected {split!r}"
                )

            tokens = tuple(record["tokens"])
            self._sentences.append(
                _Sentence(
                    record_id, record["lang"], split, tokens, tuple(record["tags"]),
                    torch.tensor(vocab.encode(tokens), dtype=torch.long, device="cpu"),
                    torch.tensor(label_ids, dtype=torch.long, device="cpu"),
                )
            )

    @property
    def split(self) -> str | None:
        """The validated partition name, or None for an empty dataset."""
        return self._sentences[0].split if self._sentences else None

    @property
    def vocabulary_fingerprint(self) -> str:
        """Identify the mapping used to encode these samples without retaining it."""
        return self._vocabulary_fingerprint

    def __len__(self) -> int:
        return len(self._sentences)

    def __getitem__(self, index: int) -> dict:
        """Return an independent sample for a zero-based, nonnegative index."""
        if not 0 <= index < len(self):
            raise IndexError(f"Dataset index {index} out of range for {len(self)} records")
        sentence = self._sentences[index]
        return {
            "id": sentence.id,
            "lang": sentence.lang,
            "split": sentence.split,
            "tokens": list(sentence.tokens),
            "tags": list(sentence.tags),
            "input_ids": sentence.input_ids.clone(),
            "label_ids": sentence.label_ids.clone(),
            "length": len(sentence.tokens),
        }

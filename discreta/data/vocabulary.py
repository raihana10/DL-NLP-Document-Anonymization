"""Shared, case-sensitive vocabulary for prepared French and English records."""

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path
from types import MappingProxyType


PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
PAD_ID = 0
UNK_ID = 1
FORMAT_VERSION = 1


def _check_min_freq(min_freq: int) -> None:
    if type(min_freq) is not int or min_freq < 1:
        raise ValueError("min_freq must be a positive integer")


def _unique_object(pairs):
    """Reject duplicate JSON keys before the parser can silently overwrite them."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate vocabulary JSON key: {key!r}")
        result[key] = value
    return result


class Vocabulary:
    """Fixed token IDs independent of the BIO label space.

    Use build() for training records and load() for a saved vocabulary.
    Frequencies include training tokens excluded by the minimum frequency.
    """

    __slots__ = ("_min_freq", "_frequencies", "_id_to_token", "_token_to_id", "_fingerprint")

    pad_id = PAD_ID
    unk_id = UNK_ID

    def __init__(self, frequencies: Mapping[str, int], min_freq: int = 1):
        _check_min_freq(min_freq)
        counts = dict(frequencies)
        for token, count in counts.items():
            if not isinstance(token, str) or not token:
                raise ValueError("Vocabulary tokens must be non-empty strings")
            if token in (PAD_TOKEN, UNK_TOKEN):
                raise ValueError(f"Reserved token in training data: {token!r}")
            if type(count) is not int or count < 1:
                raise ValueError(f"Invalid frequency for {token!r}: {count!r}")

        # Unicode string order resolves ties independently of record order or locale.
        kept = (token for token, count in counts.items() if count >= min_freq)
        ordered = sorted(kept, key=lambda token: (-counts[token], token))
        self._min_freq = min_freq
        self._frequencies = MappingProxyType(counts)
        self._id_to_token = (PAD_TOKEN, UNK_TOKEN, *ordered)
        self._token_to_id = MappingProxyType(
            {token: index for index, token in enumerate(self._id_to_token)}
        )
        # Array positions are IDs. JSON preserves token boundaries and special characters.
        ordered_tokens = json.dumps(self._id_to_token, ensure_ascii=False, separators=(",", ":"))
        self._fingerprint = hashlib.sha256(ordered_tokens.encode("utf-8")).hexdigest()

    @classmethod
    def build(cls, records: Iterable[Mapping], min_freq: int = 1) -> "Vocabulary":
        """Count tokens once across both languages, accepting only training records."""
        _check_min_freq(min_freq)
        counts = Counter()
        for position, record in enumerate(records):
            if not isinstance(record, Mapping) or record.get("split") != "train":
                raise ValueError(f"Record {position} must have split='train'")
            if record.get("lang") not in ("fr", "en"):
                raise ValueError(f"Record {position} must have lang='fr' or 'en'")
            tokens = record.get("tokens")
            if not isinstance(tokens, list) or not tokens:
                raise ValueError(f"Record {position} needs a non-empty list of tokens")
            for token in tokens:
                if not isinstance(token, str) or not token:
                    raise ValueError(f"Record {position} contains an invalid token: {token!r}")
                counts[token] += 1
        return cls(counts, min_freq)

    @property
    def min_freq(self) -> int:
        return self._min_freq

    @property
    def frequencies(self) -> Mapping[str, int]:
        return self._frequencies

    @property
    def token_to_id(self) -> Mapping[str, int]:
        return self._token_to_id

    @property
    def id_to_token(self) -> tuple[str, ...]:
        """Tokens in exact embedding row order, including both special tokens."""
        return self._id_to_token

    @property
    def fingerprint(self) -> str:
        """SHA-256 of the ordered token mapping, independent of training counts."""
        return self._fingerprint

    def __len__(self) -> int:
        return len(self._id_to_token)

    def __contains__(self, token: str) -> bool:
        return token in self._token_to_id

    def get_id(self, token: str) -> int:
        """Look up a token without adding it to the vocabulary."""
        return self._token_to_id.get(token, UNK_ID)

    def get_token(self, index: int) -> str:
        if type(index) is not int or not 0 <= index < len(self):
            raise ValueError(f"Invalid token ID {index!r}. Expected 0 to {len(self) - 1}.")
        return self._id_to_token[index]

    def encode(self, tokens: Iterable[str]) -> list[int]:
        return [self.get_id(token) for token in tokens]

    def decode(self, ids: Iterable[int]) -> list[str]:
        return [self.get_token(index) for index in ids]

    def save(self, path: str | Path) -> None:
        """Write the versioned vocabulary and original training counts as UTF-8."""
        artifact = {
            "format_version": FORMAT_VERSION,
            "min_freq": self.min_freq,
            "frequencies": dict(self.frequencies),
            "token_to_id": dict(self.token_to_id),
        }
        with Path(path).open("w", encoding="utf-8") as stream:
            json.dump(artifact, stream, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "Vocabulary":
        """Restore only artifacts whose saved IDs agree with their training counts."""
        with Path(path).open(encoding="utf-8") as stream:
            artifact = json.load(stream, object_pairs_hook=_unique_object)
        fields = {"format_version", "min_freq", "frequencies", "token_to_id"}
        if not isinstance(artifact, dict) or set(artifact) != fields:
            raise ValueError("Invalid vocabulary artifact fields")
        version = artifact["format_version"]
        if type(version) is not int or version != FORMAT_VERSION:
            raise ValueError(f"Unsupported vocabulary format version: {version!r}")
        counts = artifact["frequencies"]
        mapping = artifact["token_to_id"]
        if not isinstance(counts, dict) or not isinstance(mapping, dict):
            raise ValueError("Vocabulary frequencies and token_to_id must be objects")
        if any(type(index) is not int or index < 0 for index in mapping.values()):
            raise ValueError("Token IDs must be non-negative integers")
        if len(set(mapping.values())) != len(mapping):
            raise ValueError("Duplicate token IDs in vocabulary")
        if mapping.get(PAD_TOKEN) != PAD_ID or mapping.get(UNK_TOKEN) != UNK_ID:
            raise ValueError("Missing or incorrect special-token IDs")

        vocabulary = cls(counts, artifact["min_freq"])
        if vocabulary.token_to_id != mapping:
            raise ValueError("Token IDs are inconsistent with frequencies or min_freq")
        return vocabulary

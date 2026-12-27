"""CPU inference on normalized sentence tokens. No tokenizer or evaluation imports."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from discreta.data.labels import LABEL_TO_ID, decode_labels
from discreta.data.vocabulary import PAD_ID, Vocabulary
from discreta.models import BiLSTMConfig, BiLSTMNER


DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[1] / "modeles" / "bilstm"


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Predictor:
    """Reuse one model across requests. All tokens and predictions stay in order."""

    def __init__(self, model: BiLSTMNER, vocabulary: Vocabulary):
        if model.vocabulary_fingerprint != vocabulary.fingerprint:
            raise ValueError("Model vocabulary fingerprint mismatch")
        self.model = model.cpu().eval()
        self.vocabulary = vocabulary

    def predict_tags(self, tokens: list[str]) -> list[str]:
        """Return raw BIO tags, including any unmatched I- tags."""
        if not isinstance(tokens, list):
            raise TypeError("Expected a list of normalized tokens")
        return self.predict_batch([tokens])[0] if tokens else []

    @torch.inference_mode()
    def predict_batch(self, sentences: list[list[str]]) -> list[list[str]]:
        """Batch nonempty sentences without exposing padding in the predictions."""
        inputs = []
        for tokens in sentences:
            if not isinstance(tokens, list) or not tokens:
                raise ValueError("Expected nonempty token lists in a batch")
            if any(not isinstance(t, str) or not t for t in tokens):
                raise ValueError("Tokens must be nonempty strings")
            inputs.append(torch.tensor(self.vocabulary.encode(tokens), dtype=torch.long, device="cpu"))
        if not inputs:
            return []
        lengths = torch.tensor([len(row) for row in inputs], dtype=torch.long, device="cpu")
        padded = pad_sequence(inputs, batch_first=True, padding_value=PAD_ID)
        ids = self.model(padded, lengths).argmax(dim=-1)
        return [decode_labels(row[:len(tokens)].tolist())
                for row, tokens in zip(ids, sentences, strict=True)]


def load_predictor(model_dir: str | Path = DEFAULT_MODEL_DIR) -> Predictor:
    """Validate and load the four deployment files once at application startup."""
    directory = Path(model_dir)
    meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if meta.get("format_version") != 1 or meta.get("label_to_id") != dict(LABEL_TO_ID):
        raise ValueError("Incompatible model format or BIO mapping")
    if config != meta.get("model_config") or not isinstance(config, dict):
        raise ValueError("Model configuration mismatch")
    architecture = BiLSTMConfig(**config)
    if architecture.to_dict() != config:
        raise ValueError("Incomplete model configuration")
    vocab = Vocabulary.load(directory / "vocabulary.json")
    if vocab.fingerprint != meta.get("vocabulary_fingerprint"):
        raise ValueError("Deployment vocabulary fingerprint mismatch")
    weights = directory / "weights.pt"
    if file_sha256(weights) != meta.get("weights_sha256"):
        raise ValueError("Deployment weights checksum mismatch")
    model = BiLSTMNER(architecture, vocab)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return Predictor(model, vocab)


@lru_cache(maxsize=1)
def _default_predictor() -> Predictor:
    return load_predictor()


def predict_tags(tokens: list[str]) -> list[str]:
    """Convenience entry point using the default bundle, cached per process."""
    return _default_predictor().predict_tags(tokens)

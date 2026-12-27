"""Bilingual NER model and inference contract.

The selected deployment bundle under modeles/bilstm/ contains weights.pt
(state dict, including embeddings), vocabulary.json (Vocabulary.save),
config.json (BiLSTMConfig.to_dict) and metadata.json (vocabulary fingerprint,
label IDs, preprocessing policy and validation selection details). Verify the
mapping and configuration before loading the weights.

The discreta.inference.predict_tags(tokens: list[str]) -> list[str] interface consumes
one sentence of normalized TokenPosition.texte values. Return one BIO string
per token in order, including unknowns, and [] for empty input. The tokenizer
retains the original text and offsets for extraire_entites_bio.
"""

from .bilstm import BiLSTMNER
from .config import BiLSTMConfig
from .embeddings import build_embedding
from .encoder import BiLSTMEncoder

__all__ = ["BiLSTMConfig", "BiLSTMEncoder", "BiLSTMNER", "build_embedding"]

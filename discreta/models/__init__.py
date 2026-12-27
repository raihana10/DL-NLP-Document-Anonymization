"""Bilingual NER model configuration and future inference contract.

The selected deployment bundle under modeles/bilstm/ will contain weights.pt
(state dict, including embeddings), vocabulary.json (Vocabulary.save),
config.json (BiLSTMConfig.to_dict) and metadata.json (vocabulary fingerprint,
label IDs, preprocessing policy and validation selection details). Verify the
mapping and configuration before loading the weights.

The future predict_tags(tokens: list[str]) -> list[str] interface consumes
one sentence of normalized TokenPosition.texte values. Return one BIO string
per token in order, including unknowns, and [] for empty input. The tokenizer
retains the original text and offsets for extraire_entites_bio.
"""

from .config import BiLSTMConfig

__all__ = ["BiLSTMConfig"]

"""One token embedding table shared by French and English NER batches."""

import torch
from torch import nn

from discreta.data.vocabulary import PAD_ID, Vocabulary
from .config import BiLSTMConfig


def build_embedding(
    config: BiLSTMConfig,
    vocabulary: Vocabulary,
    *,
    pretrained_weights: torch.Tensor | None = None,
    pretrained_vocabulary_fingerprint: str | None = None,
    freeze: bool = False,
) -> nn.Embedding:
    """Build a CPU float32 table for torch.long input_ids [B, T].

    IDs must be in [0, vocab_size). PyTorch handles invalid indices. The result
    of lookup is [B, T, embedding_dim]. Random weights use the caller's RNG and
    must be trainable so that their initially arbitrary vectors can learn.

    External rows must follow vocabulary.id_to_token order. Supply the fingerprint
    recorded when preparing the matrix. Only PAD is zeroed in the private copy.
    UNK and all other rows keep their converted values and share the freeze policy.
    """
    if not isinstance(config, BiLSTMConfig):
        raise TypeError("config must be a BiLSTMConfig instance")
    if not isinstance(vocabulary, Vocabulary):
        raise TypeError("vocabulary must be a Vocabulary instance")
    if config.vocab_size != len(vocabulary):
        raise ValueError(
            f"config.vocab_size={config.vocab_size} differs from vocabulary size {len(vocabulary)}"
        )
    if config.padding_idx != PAD_ID or vocabulary.pad_id != PAD_ID:
        raise ValueError(f"config.padding_idx and vocabulary.pad_id must both equal {PAD_ID}")
    if not isinstance(freeze, bool):
        raise TypeError("freeze must be a boolean")

    fingerprint = pretrained_vocabulary_fingerprint
    if pretrained_weights is None:
        if fingerprint is not None:
            raise ValueError("pretrained_vocabulary_fingerprint requires pretrained_weights")
        if freeze:
            raise ValueError("freeze=True requires pretrained_weights")
        return nn.Embedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.embedding_dim,
            padding_idx=PAD_ID,
            device="cpu",
            dtype=torch.float32,
        )

    if not isinstance(pretrained_weights, torch.Tensor):
        raise TypeError("pretrained_weights must be a PyTorch tensor")
    if pretrained_weights.layout != torch.strided or pretrained_weights.is_nested:
        raise ValueError("pretrained_weights must be a dense matrix")
    if pretrained_weights.is_meta:
        raise ValueError("pretrained_weights must contain data, not a meta tensor")
    expected = (config.vocab_size, config.embedding_dim)
    if pretrained_weights.shape != expected:
        raise ValueError(
            f"Expected pretrained_weights shape {expected}, got {tuple(pretrained_weights.shape)}"
        )
    supported_dtypes = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
    if pretrained_weights.dtype not in supported_dtypes:
        raise TypeError("pretrained_weights must use float16, bfloat16, float32 or float64")
    if not isinstance(fingerprint, str) or not fingerprint:
        raise ValueError("pretrained_weights require a vocabulary fingerprint")
    if fingerprint != vocabulary.fingerprint:
        raise ValueError("Pretrained vocabulary fingerprint differs from the shared vocabulary")

    # from_pretrained can share storage. Copy even for existing CPU float32 weights.
    weights = pretrained_weights.detach().to(device="cpu", dtype=torch.float32, copy=True)
    # Check before clearing PAD, including any overflow during float32 conversion.
    if not torch.isfinite(weights).all():
        raise ValueError("pretrained_weights must contain only finite float32 values")
    weights[PAD_ID].zero_()
    return nn.Embedding.from_pretrained(weights, freeze=freeze, padding_idx=PAD_ID)

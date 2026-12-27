"""Bilingual token classification with one shared embedding table."""

import torch
from torch import nn

from discreta.data.vocabulary import Vocabulary
from .config import BiLSTMConfig
from .embeddings import build_embedding
from .encoder import BiLSTMEncoder


class BiLSTMNER(nn.Module):
    """Produce raw BIO logits for French and English using the same parameters.

    Pretrained rows follow vocabulary.id_to_token order. Pass the fingerprint
    recorded with the matrix and set freeze=True to train only the upper layers.
    """

    def __init__(
        self,
        config: BiLSTMConfig,
        vocabulary: Vocabulary,
        *,
        pretrained_weights: torch.Tensor | None = None,
        pretrained_vocabulary_fingerprint: str | None = None,
        freeze: bool = False,
    ):
        super().__init__()
        self.embedding = build_embedding(
            config,
            vocabulary,
            pretrained_weights=pretrained_weights,
            pretrained_vocabulary_fingerprint=pretrained_vocabulary_fingerprint,
            freeze=freeze,
        )
        self.config = config
        self.vocabulary_fingerprint = vocabulary.fingerprint
        self.encoder = BiLSTMEncoder(config)
        self.dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Linear(
            2 * config.hidden_dim, config.num_classes, device="cpu", dtype=torch.float32
        )

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Map long IDs [B, T] and CPU lengths [B] to logits [B, T, num_classes].

        Padded positions can contain the classifier bias. Exclude them from
        the loss with LABEL_PAD_ID and from decoding with the batch mask.
        """
        if not isinstance(input_ids, torch.Tensor) or input_ids.dtype != torch.long:
            raise TypeError("input_ids must be a torch.long tensor")
        if input_ids.layout != torch.strided or input_ids.is_nested or input_ids.ndim != 2:
            raise ValueError("input_ids must be a dense [B, T] tensor")
        if input_ids.device != self.embedding.weight.device:
            raise ValueError("input_ids must be on the embedding device")
        states = self.encoder(self.embedding(input_ids), lengths)
        return self.classifier(self.dropout(states))

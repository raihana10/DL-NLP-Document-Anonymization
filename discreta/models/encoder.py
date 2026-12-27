"""Packed bidirectional sentence encoder for right-padded token embeddings."""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .config import BiLSTMConfig


class BiLSTMEncoder(nn.Module):
    """Encode [B, T, E] as [B, T, 2H] in input order, with zero padded states."""

    def __init__(self, config: BiLSTMConfig):
        super().__init__()
        if not isinstance(config, BiLSTMConfig):
            raise TypeError("config must be a BiLSTMConfig instance")
        self.lstm = nn.LSTM(
            input_size=config.embedding_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.num_layers,
            batch_first=True,
            bidirectional=config.bidirectional,
            dropout=0.0,
            device="cpu",
            dtype=torch.float32,
        )

    def forward(self, embeddings: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Use the first lengths[b] positions of each row, starting with fresh states."""
        if not isinstance(embeddings, torch.Tensor):
            raise TypeError("embeddings must be a tensor")
        if embeddings.layout != torch.strided or embeddings.is_nested or embeddings.ndim != 3:
            raise ValueError("embeddings must be a dense [B, T, E] tensor")
        batch_size, width, features = embeddings.shape
        if batch_size == 0 or width == 0:
            raise ValueError("embeddings must have a nonempty batch and time dimension")
        if features != self.lstm.input_size:
            raise ValueError(f"Expected embedding dimension {self.lstm.input_size}, got {features}")
        weight = self.lstm.weight_ih_l0
        if embeddings.dtype != weight.dtype:
            raise TypeError(f"embeddings must match the encoder dtype {weight.dtype}")
        if embeddings.device != weight.device:
            raise ValueError(f"embeddings must be on the encoder device {weight.device}")

        if not isinstance(lengths, torch.Tensor) or lengths.dtype != torch.long:
            raise TypeError("lengths must be a torch.long tensor")
        if lengths.device.type != "cpu":
            raise ValueError("lengths must remain on CPU for packed sequences")
        if lengths.layout != torch.strided or lengths.is_nested or lengths.shape != (batch_size,):
            raise ValueError(f"lengths must be a dense vector with shape [{batch_size}]")
        if ((lengths < 1) | (lengths > width)).any():
            raise ValueError(f"lengths must be between 1 and {width} inclusive")

        packed = pack_padded_sequence(embeddings, lengths, batch_first=True, enforce_sorted=False)
        encoded, _ = self.lstm(packed)
        # Unpacking reverses the internal sort, even when lengths tie. Keep any
        # extra right padding beyond the longest sentence in the input tensor.
        states, _ = pad_packed_sequence(encoded, batch_first=True, total_length=width)
        return states

"""Architecture contract for one shared French and English NER model.

The future forward pass takes torch.long input_ids [B, T] and CPU torch.long
lengths [B]. Embedding produces [B, T, embedding_dim]. Pack with batch_first=True
and enforce_sorted=False, run a bidirectional, batch-first LSTM, then unpack
with batch_first=True and total_length=T to restore the input order and width.

Apply one explicit dropout to [B, T, 2 * hidden_dim] before the linear projection.
Keep LSTM dropout at zero for every depth. It acts only between stacked layers
and would have no effect with one layer. Return raw logits [B, T, NUM_CLASSES]
at every position without softmax, sigmoid or BIO decoding. The batch also
provides torch.long label_ids [B, T] for CrossEntropyLoss(ignore_index=LABEL_PAD_ID)
and a torch.bool mask [B, T] selecting real tokens.

Embeddings will start as random trainable weights or an external matrix of
shape [vocab_size, embedding_dim] with optional freezing. Require matrix rows
in Vocabulary.id_to_token order and check the supplied fingerprint against
the training Vocabulary.fingerprint. Keep the PAD_ID row zero in either mode.
Separately trained French and English vectors need a verified shared space.
"""

from dataclasses import asdict, dataclass

from discreta.data.labels import NUM_CLASSES
from discreta.data.vocabulary import PAD_ID, UNK_ID


@dataclass(frozen=True, slots=True)
class BiLSTMConfig:
    """Initial experimental settings for a vocabulary of size len(train_vocab).

    hidden_dim is the number of units per direction. The class count, padding
    index and directionality are fixed and included in the metadata.
    """

    vocab_size: int
    embedding_dim: int = 100
    hidden_dim: int = 128
    num_layers: int = 1
    dropout: float = 0.3
    num_classes: int = NUM_CLASSES
    padding_idx: int = PAD_ID
    bidirectional: bool = True

    def __post_init__(self) -> None:
        min_size = max(PAD_ID, UNK_ID) + 1
        if type(self.vocab_size) is not int or self.vocab_size < min_size:
            raise ValueError(f"vocab_size must be an integer >= {min_size} to include PAD and UNK")
        for name in ("embedding_dim", "hidden_dim", "num_layers"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")

        # The chained comparison also rejects NaN and both infinities.
        if type(self.dropout) not in (int, float) or not 0 <= self.dropout < 1:
            raise ValueError("dropout must be a finite number in [0, 1)")
        if type(self.num_classes) is not int or self.num_classes != NUM_CLASSES:
            raise ValueError(f"num_classes must be the integer {NUM_CLASSES}")
        if type(self.padding_idx) is not int or self.padding_idx != PAD_ID:
            raise ValueError(f"padding_idx must be the integer {PAD_ID}")
        if self.bidirectional is not True:
            raise ValueError("bidirectional must be True")

    def to_dict(self) -> dict[str, int | float | bool]:
        """Return independent, JSON-compatible metadata for BiLSTMConfig(**metadata)."""
        return asdict(self)

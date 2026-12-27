"""Configuration and Phase 2 compatibility checks without building model layers."""

import json
from dataclasses import FrozenInstanceError

import pytest

from discreta.data.labels import LABEL_PAD_ID, NUM_CLASSES
from discreta.data.vocabulary import PAD_ID, UNK_ID, Vocabulary
from discreta.models import BiLSTMConfig


def test_defaults_with_shared_training_vocabulary(synthetic_train_records):
    vocab = Vocabulary.build(synthetic_train_records)
    config = BiLSTMConfig(vocab_size=len(vocab))

    assert config.vocab_size == len(vocab) == 28
    assert config.embedding_dim == 100
    assert config.hidden_dim == 128
    assert config.num_layers == 1
    assert config.dropout == 0.3
    assert config.num_classes == NUM_CLASSES == 9
    assert config.padding_idx == vocab.pad_id == PAD_ID == 0
    assert config.bidirectional is True


def test_vocab_size_is_required():
    with pytest.raises(TypeError, match="vocab_size"):
        BiLSTMConfig()


def test_vocabulary_with_only_special_tokens_is_supported():
    config = BiLSTMConfig(vocab_size=2)
    assert config.vocab_size == max(PAD_ID, UNK_ID) + 1


@pytest.mark.parametrize("dropout", [0, 0.0, 0.3, 0.5, 0.999])
def test_experimental_settings(dropout):
    config = BiLSTMConfig(
        vocab_size=42, embedding_dim=300, hidden_dim=64, num_layers=2, dropout=dropout
    )
    assert config.embedding_dim == 300
    assert config.hidden_dim == 64
    assert config.num_layers == 2
    assert config.dropout == dropout
    assert config.bidirectional is True


@pytest.mark.parametrize("size", [-1, 0, 1, 2.0, True, False, "28", None])
def test_invalid_vocab_size(size):
    with pytest.raises(ValueError, match="vocab_size"):
        BiLSTMConfig(vocab_size=size)


@pytest.mark.parametrize("field", ["embedding_dim", "hidden_dim", "num_layers"])
@pytest.mark.parametrize("value", [0, -1, 1.5, True, False, "1", None])
def test_invalid_dimensions_and_depth(field, value):
    with pytest.raises(ValueError, match=field):
        BiLSTMConfig(vocab_size=28, **{field: value})


@pytest.mark.parametrize(
    "value",
    [-0.01, 1, 1.5, float("nan"), float("inf"), float("-inf"), True, False, "0.3", None],
)
def test_invalid_dropout(value):
    with pytest.raises(ValueError, match="dropout"):
        BiLSTMConfig(vocab_size=28, dropout=value)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("num_classes", 8),
        ("num_classes", 10),
        ("num_classes", 9.0),
        ("num_classes", True),
        ("padding_idx", UNK_ID),
        ("padding_idx", LABEL_PAD_ID),
        ("padding_idx", 0.0),
        ("padding_idx", False),
        ("bidirectional", False),
        ("bidirectional", 1),
        ("bidirectional", "True"),
    ],
)
def test_fixed_architecture_rejects_incompatible_values(field, value):
    with pytest.raises(ValueError, match=field):
        BiLSTMConfig(vocab_size=28, **{field: value})


def test_config_is_immutable():
    config = BiLSTMConfig(vocab_size=28)
    with pytest.raises(FrozenInstanceError):
        config.dropout = 0.5


def test_metadata_is_independent_and_round_trips_through_json():
    config = BiLSTMConfig(
        vocab_size=42, embedding_dim=64, hidden_dim=32, num_layers=3, dropout=0.5
    )
    metadata = config.to_dict()
    assert metadata == {
        "vocab_size": 42,
        "embedding_dim": 64,
        "hidden_dim": 32,
        "num_layers": 3,
        "dropout": 0.5,
        "num_classes": NUM_CLASSES,
        "padding_idx": PAD_ID,
        "bidirectional": True,
    }
    assert BiLSTMConfig(**json.loads(json.dumps(metadata))) == config
    metadata["hidden_dim"] = 99
    assert config.hidden_dim == 32

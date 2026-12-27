"""Synthetic embedding checks. No pretrained artifacts or NER training are used."""

import pytest
import torch
from torch import nn

from discreta.data.dataloaders import DataLoaderConfig, build_dataloader
from discreta.data.dataset import NERDataset
from discreta.data.vocabulary import PAD_ID, UNK_ID, Vocabulary
from discreta.models import BiLSTMConfig
from discreta.models.embeddings import build_embedding


@pytest.fixture
def vocab(synthetic_train_records):
    return Vocabulary.build(synthetic_train_records)


@pytest.fixture
def config(vocab):
    return BiLSTMConfig(vocab_size=len(vocab))


@pytest.fixture
def matrix(config):
    # Nonzero PAD and distinct rows make accidental clearing or reordering visible.
    shape = (config.vocab_size, config.embedding_dim)
    return torch.arange(1, 1 + shape[0] * shape[1], dtype=torch.float32).reshape(shape) / 10


def from_matrix(config, vocab, weights, *, freeze=False):
    return build_embedding(
        config, vocab, pretrained_weights=weights,
        pretrained_vocabulary_fingerprint=vocab.fingerprint, freeze=freeze,
    )


def test_random_defaults(config, vocab):
    layer = build_embedding(config, vocab)
    assert isinstance(layer, nn.Embedding)
    assert layer.padding_idx == PAD_ID
    assert layer.weight.shape == (len(vocab), 100)
    assert layer.weight.dtype == torch.float32
    assert layer.weight.device.type == "cpu"
    assert layer.weight.requires_grad
    assert sum(p.numel() for p in layer.parameters()) == 2800
    assert torch.isfinite(layer.weight).all()
    assert torch.count_nonzero(layer.weight[PAD_ID]) == 0
    assert torch.count_nonzero(layer.weight[UNK_ID]) > 0


def test_random_initialization_follows_external_rng(config, vocab):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        first = build_embedding(config, vocab)
        second = build_embedding(config, vocab)
        torch.manual_seed(42)
        assert torch.equal(first.weight, build_embedding(config, vocab).weight)
        assert torch.equal(second.weight, build_embedding(config, vocab).weight)
        torch.manual_seed(43)
        other = build_embedding(config, vocab)
    assert not torch.equal(first.weight[2:], second.weight[2:])
    assert not torch.equal(first.weight[2:], other.weight[2:])


def test_invalid_interface_types(config, vocab):
    with pytest.raises(TypeError, match="BiLSTMConfig"):
        build_embedding(config.to_dict(), vocab)
    with pytest.raises(TypeError, match="Vocabulary"):
        build_embedding(config, vocab.id_to_token)


def test_mismatched_size(vocab):
    with pytest.raises(ValueError, match="vocab_size"):
        build_embedding(BiLSTMConfig(vocab_size=len(vocab) + 1), vocab)


def test_incompatible_padding_index(config, vocab, monkeypatch):
    monkeypatch.setattr(Vocabulary, "pad_id", UNK_ID)
    with pytest.raises(ValueError, match="padding_idx"):
        build_embedding(config, vocab)


@pytest.mark.parametrize("value", [0, 1, None, "False"])
def test_freeze_requires_boolean(config, vocab, value):
    with pytest.raises(TypeError, match="freeze"):
        build_embedding(config, vocab, freeze=value)


def test_random_initialization_rejects_pretrained_options(config, vocab):
    with pytest.raises(ValueError, match="freeze"):
        build_embedding(config, vocab, freeze=True)
    with pytest.raises(ValueError, match="fingerprint"):
        build_embedding(config, vocab, pretrained_vocabulary_fingerprint=vocab.fingerprint)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("freeze", [False, True])
def test_pretrained_preserves_rows_and_owns_storage(config, vocab, matrix, dtype, freeze):
    source = matrix.to(dtype).requires_grad_()
    original = source.detach().clone()
    layer = from_matrix(config, vocab, source, freeze=freeze)
    assert layer.weight.dtype == torch.float32
    assert layer.weight.device.type == "cpu"
    assert layer.weight.requires_grad is (not freeze)
    assert layer.weight.is_leaf
    assert layer.padding_idx == PAD_ID
    assert layer.weight.data_ptr() != source.data_ptr()
    assert torch.equal(source, original)
    expected = original.float().clone()
    expected[PAD_ID].zero_()
    assert torch.equal(layer.weight, expected)
    assert torch.equal(layer.weight[UNK_ID], original[UNK_ID].float())
    with torch.no_grad():
        source.fill_(-10)
    assert torch.equal(layer.weight, expected)


@pytest.mark.parametrize("fingerprint", [None, "", 42, "wrong"])
def test_missing_or_wrong_fingerprint(config, vocab, matrix, fingerprint):
    with pytest.raises(ValueError, match="fingerprint"):
        build_embedding(
            config, vocab, pretrained_weights=matrix,
            pretrained_vocabulary_fingerprint=fingerprint,
        )


def test_equal_size_different_mapping_rejected(config, vocab, matrix):
    changed = Vocabulary({**vocab.frequencies, "John": 100})
    assert len(changed) == len(vocab)
    assert changed.get_id("John") != vocab.get_id("John")
    with pytest.raises(ValueError, match="fingerprint"):
        build_embedding(
            config, changed, pretrained_weights=matrix,
            pretrained_vocabulary_fingerprint=vocab.fingerprint,
        )


def test_restored_mapping_accepted(config, vocab, matrix, tmp_path):
    path = tmp_path / "vocabulary.json"
    vocab.save(path)
    restored = Vocabulary.load(path)
    assert restored is not vocab
    layer = build_embedding(
        config, restored, pretrained_weights=matrix,
        pretrained_vocabulary_fingerprint=vocab.fingerprint,
    )
    assert torch.equal(layer.weight[1:], matrix[1:])


def test_non_tensor_weights(config, vocab, matrix):
    with pytest.raises(TypeError, match="tensor"):
        from_matrix(config, vocab, matrix.tolist())


@pytest.mark.parametrize("shape", [(), (2800,), (1, 28, 100), (27, 100), (28, 99), (100, 28)])
def test_invalid_weight_shape(config, vocab, shape):
    with pytest.raises(ValueError, match="shape"):
        from_matrix(config, vocab, torch.zeros(shape))


@pytest.mark.parametrize("dtype", [torch.long, torch.bool, torch.complex64])
def test_unsupported_dtype(config, vocab, matrix, dtype):
    with pytest.raises(TypeError, match="float"):
        from_matrix(config, vocab, matrix.to(dtype))


def test_rejects_sparse_or_unmaterialized_weights(config, vocab, matrix):
    with pytest.raises(ValueError, match="dense"):
        from_matrix(config, vocab, matrix.to_sparse())
    with pytest.raises(ValueError, match="meta"):
        from_matrix(config, vocab, matrix.to("meta"))


@pytest.mark.parametrize(
    ("row", "value"),
    [(PAD_ID, float("nan")), (UNK_ID, float("inf")), (2, float("-inf")), (3, 1e100)],
)
def test_nonfinite_values_including_float32_overflow(config, vocab, matrix, row, value):
    weights = matrix.double()
    weights[row, 0] = value
    with pytest.raises(ValueError, match="finite"):
        from_matrix(config, vocab, weights)


@pytest.mark.parametrize("pretrained", [False, True])
def test_trainable_gradients_and_update(config, vocab, matrix, pretrained):
    original = matrix.clone()
    matrix.requires_grad_()
    layer = from_matrix(config, vocab, matrix) if pretrained else build_embedding(config, vocab)
    optimizer = torch.optim.SGD(layer.parameters(), lr=0.25)
    before = layer.weight.detach().clone()
    used = vocab.get_id("Rabat")
    ids = torch.tensor([[used, UNK_ID, used, PAD_ID]])
    layer(ids).sum().backward()

    # Each lookup contributes one per component except PAD. All unused rows stay zero.
    expected_grad = torch.zeros_like(before)
    expected_grad[used].fill_(2)
    expected_grad[UNK_ID].fill_(1)
    assert torch.equal(layer.weight.grad, expected_grad)
    assert matrix.grad is None
    optimizer.step()
    assert torch.equal(layer.weight, before - 0.25 * expected_grad)
    assert torch.count_nonzero(layer.weight[PAD_ID]) == 0
    assert torch.equal(matrix, original)


def test_frozen_weights_unchanged_during_backward_and_step(config, vocab, matrix):
    layer = from_matrix(config, vocab, matrix, freeze=True)
    before = layer.weight.detach().clone()
    assert not layer.weight.requires_grad
    # A trainable scalar keeps backward active without building a model.
    scalar = nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.SGD([layer.weight, scalar], lr=0.01)
    output = layer(torch.tensor([[PAD_ID, UNK_ID, vocab.get_id("Rabat")]]))
    assert not output.requires_grad
    (output.sum() * scalar).backward()
    assert layer.weight.grad is None
    optimizer.step()
    assert scalar.item() != 1.0
    assert torch.equal(layer.weight, before)


@pytest.mark.parametrize("dim", [1, 16, 100, 300])
def test_bilingual_padded_training_batch(vocab, synthetic_train_records, dim):
    dataset = NERDataset(synthetic_train_records, vocab)
    loader = build_dataloader(dataset, "train", DataLoaderConfig(batch_size=6))
    batch = next(iter(loader))
    ids = batch["input_ids"]
    original = ids.clone()
    assert ids.dtype == torch.long
    assert ids.shape == (6, 7)
    assert (~batch["mask"]).any()
    layer = build_embedding(BiLSTMConfig(len(vocab), embedding_dim=dim), vocab)
    output = layer(ids)
    assert output.shape == (6, 7, dim)
    assert torch.equal(ids, original)
    assert torch.equal(output, layer.weight[original])
    assert torch.count_nonzero(output[~batch["mask"]]) == 0

    shared = ids == vocab.get_id("Rabat")
    rows = shared.any(dim=1).nonzero().flatten().tolist()
    assert {batch["langs"][row] for row in rows} == {"fr", "en"}
    first, second = output[shared]
    assert torch.equal(first, second)


@pytest.mark.parametrize("batch_size", [1, 2])
def test_validation_batches_preserve_unknowns(
    config, vocab, matrix, synthetic_val_records, batch_size
):
    dataset = NERDataset(synthetic_val_records, vocab)
    loader = build_dataloader(dataset, "val", DataLoaderConfig(batch_size=batch_size))
    layer = from_matrix(config, vocab, matrix)
    for batch in loader:
        ids = batch["input_ids"]
        original = ids.clone()
        output = layer(ids)
        assert output.shape == (batch_size, 4, config.embedding_dim)
        assert torch.equal(ids, original)
        unknowns = output[original == UNK_ID]
        assert len(unknowns) > 0
        assert torch.equal(unknowns, matrix[UNK_ID].expand_as(unknowns))


@pytest.mark.parametrize("invalid_id", [-1, 28])
def test_invalid_indices_use_native_embedding_errors(config, vocab, invalid_id):
    layer = build_embedding(config, vocab)
    with pytest.raises(IndexError):
        layer(torch.tensor([[invalid_id]]))

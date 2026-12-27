"""End-to-end synthetic checks for bilingual token logits and gradients."""

import pytest
import torch
from torch import nn

from discreta.data.dataloaders import DataLoaderConfig, build_dataloader
from discreta.data.dataset import NERDataset
from discreta.data.labels import LABEL_PAD_ID, NUM_CLASSES
from discreta.data.vocabulary import PAD_ID, UNK_ID, Vocabulary
from discreta.models import BiLSTMConfig, BiLSTMEncoder, BiLSTMNER


@pytest.fixture
def vocab(synthetic_train_records):
    return Vocabulary.build(synthetic_train_records)


@pytest.fixture
def batch(vocab, synthetic_train_records):
    dataset = NERDataset(synthetic_train_records, vocab, strict_bio=True)
    loader = build_dataloader(dataset, "train", DataLoaderConfig(batch_size=len(dataset)))
    return next(iter(loader))


@pytest.fixture
def config(vocab):
    return BiLSTMConfig(len(vocab), embedding_dim=6, hidden_dim=5)


def parameter_count(module):
    return sum(p.numel() for p in module.parameters())


def test_default_model_parameters(vocab):
    config = BiLSTMConfig(len(vocab))
    model = BiLSTMNER(config, vocab)
    assert model.config == config
    assert model.vocabulary_fingerprint == vocab.fingerprint
    assert isinstance(model.encoder, BiLSTMEncoder)
    assert model.embedding.padding_idx == PAD_ID == 0
    assert model.embedding.weight.requires_grad
    assert model.classifier.in_features == 256
    assert model.classifier.out_features == NUM_CLASSES == 9
    assert parameter_count(model.embedding) == 2800
    assert parameter_count(model.encoder) == 235520
    assert parameter_count(model.classifier) == 2313
    assert parameter_count(model) == 240633


def test_bilingual_dataloader_backward_and_ignored_padding(vocab, config, batch):
    model = BiLSTMNER(config, vocab)
    ids, lengths = batch["input_ids"], batch["lengths"]
    labels, mask = batch["label_ids"], batch["mask"]
    assert set(batch["langs"]) == {"fr", "en"}
    assert torch.equal(labels == LABEL_PAD_ID, ~mask)
    assert mask.sum() == 33 and (~mask).sum() == 9
    logits = model(ids, lengths)
    assert logits.shape == (6, 7, NUM_CLASSES)
    assert torch.isfinite(logits).all()
    logits.retain_grad()
    criterion = nn.CrossEntropyLoss(ignore_index=LABEL_PAD_ID)
    loss = criterion(logits.transpose(1, 2), labels)
    torch.testing.assert_close(loss, criterion(logits[mask], labels[mask]))
    loss.backward()
    assert torch.count_nonzero(logits.grad[~mask]) == 0
    assert torch.count_nonzero(logits.grad[mask]) > 0
    assert torch.count_nonzero(model.embedding.weight.grad[PAD_ID]) == 0
    for name, param in model.named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name
        assert torch.count_nonzero(param.grad) > 0, name


def test_eval_logits_are_independent_of_batch_and_padding(config, vocab, batch):
    model = BiLSTMNER(config, vocab).eval()
    ids, lengths = batch["input_ids"], batch["lengths"]
    original = ids.clone()
    logits = model(ids, lengths)
    changed = ids.clone()
    changed[~batch["mask"]] = UNK_ID
    wider = torch.cat([changed, torch.full((len(ids), 2), UNK_ID)], dim=1)
    extended = model(wider, lengths)
    assert extended.shape == (6, 9, 9)
    for i, size in enumerate(lengths.tolist()):
        single = model(ids[i:i + 1, :size], lengths[i:i + 1])
        torch.testing.assert_close(logits[i, :size], single[0])
        torch.testing.assert_close(logits[i, :size], extended[i, :size])
    assert torch.equal(ids, original)


@pytest.mark.parametrize("p", [0.3, 0.5])
def test_only_output_dropout_is_active_in_training(vocab, batch, p):
    config = BiLSTMConfig(len(vocab), embedding_dim=8, hidden_dim=8, num_layers=2, dropout=p)
    model = BiLSTMNER(config, vocab)
    assert [m for m in model.modules() if isinstance(m, nn.Dropout)] == [model.dropout]
    assert model.dropout.p == p
    assert model.encoder.lstm.dropout == 0.0
    ids, lengths = batch["input_ids"], batch["lengths"]
    model.train()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        first = model(ids, lengths)
        torch.manual_seed(8)
        second = model(ids, lengths)
    assert not torch.equal(first[batch["mask"]], second[batch["mask"]])
    model.eval()
    logits = model(ids, lengths)
    torch.testing.assert_close(model(ids, lengths), logits)
    # A direct linear projection verifies raw scores, including bias on padding.
    states = model.encoder(model.embedding(ids), lengths)
    torch.testing.assert_close(logits, model.classifier(states))
    assert not torch.equal(first, logits)


@pytest.mark.parametrize("freeze", [False, True])
def test_pretrained_matrix_and_gradient_policy(config, vocab, freeze):
    matrix = torch.linspace(-1, 1, len(vocab) * config.embedding_dim).reshape(len(vocab), -1)
    model = BiLSTMNER(
        config, vocab, pretrained_weights=matrix,
        pretrained_vocabulary_fingerprint=vocab.fingerprint, freeze=freeze,
    )
    weights = model.embedding.weight
    assert torch.equal(weights[1:], matrix[1:])
    assert torch.count_nonzero(weights[PAD_ID]) == 0
    assert weights.requires_grad is (not freeze)
    frozen_count = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    assert frozen_count == (matrix.numel() if freeze else 0)
    ids = torch.tensor([[UNK_ID, vocab.get_id("Rabat"), PAD_ID]])
    model.eval()  # Deterministic dropout behavior, still tracking gradients.
    model(ids, torch.tensor([2]))[0, :2].square().sum().backward()
    if freeze:
        assert weights.grad is None
    else:
        assert torch.count_nonzero(weights.grad[UNK_ID]) > 0
        assert torch.count_nonzero(weights.grad[PAD_ID]) == 0
    assert torch.count_nonzero(model.encoder.lstm.weight_ih_l0.grad) > 0
    assert torch.count_nonzero(model.classifier.weight.grad) > 0


def test_equal_size_foreign_pretrained_mapping_rejected(config, vocab):
    foreign = Vocabulary({**vocab.frequencies, "John": 100})
    assert len(foreign) == len(vocab)
    with pytest.raises(ValueError, match="fingerprint"):
        BiLSTMNER(
            config, vocab, pretrained_weights=torch.ones(len(vocab), config.embedding_dim),
            pretrained_vocabulary_fingerprint=foreign.fingerprint,
        )


def test_fixed_seed_reproduces_weights_and_training_logits(config, vocab, batch):
    def run(seed):
        torch.manual_seed(seed)
        model = BiLSTMNER(config, vocab)
        return model.state_dict(), model(batch["input_ids"], batch["lengths"])

    with torch.random.fork_rng(devices=[]):
        weights, scores = run(42)
        repeated, same = run(42)
        _, other = run(43)
    assert all(torch.equal(value, repeated[key]) for key, value in weights.items())
    assert torch.equal(scores, same)
    assert not torch.equal(scores, other)


@pytest.mark.parametrize(
    ("ids", "error"),
    [
        ([[1, 2]], TypeError),
        (torch.tensor([[1.0, 2.0]]), TypeError),
        (torch.tensor([[1, 2]], dtype=torch.int32), TypeError),
        (torch.tensor([1, 2]), ValueError),
        (torch.tensor([[[1, 2]]]), ValueError),
        (torch.tensor([[1, 2]], device="meta"), ValueError),
        (torch.tensor([[1, 2]]).to_sparse(), ValueError),
    ],
)
def test_invalid_input_ids(config, vocab, ids, error):
    with pytest.raises(error, match="input_ids"):
        BiLSTMNER(config, vocab)(ids, torch.tensor([2]))


def test_model_rejects_invalid_lengths_and_out_of_range_ids(config, vocab):
    model = BiLSTMNER(config, vocab)
    with pytest.raises(ValueError, match="lengths"):
        model(torch.tensor([[1, 2]]), torch.tensor([3]))
    with pytest.raises(IndexError):
        model(torch.tensor([[len(vocab)]]), torch.tensor([1]))

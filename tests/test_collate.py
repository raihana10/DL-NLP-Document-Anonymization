"""Dynamic padding, alignment and isolation checks on synthetic NER samples."""

from copy import deepcopy

import pytest
import torch
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from discreta.data.collate import collate_ner_batch
from discreta.data.dataset import NERDataset
from discreta.data.labels import LABEL_PAD_ID, LABEL_TO_ID, NUM_CLASSES
from discreta.data.vocabulary import PAD_ID, UNK_ID, Vocabulary


@pytest.fixture
def vocab(synthetic_train_records):
    return Vocabulary.build(synthetic_train_records)


@pytest.fixture
def train(synthetic_train_records, vocab):
    return NERDataset(synthetic_train_records, vocab)


@pytest.fixture
def samples(train):
    # Deliberately unsorted lengths, with an entity-free French sentence first.
    return [train[2], train[3], train[0]]


def test_bilingual_batch_contract_and_alignment(samples):
    batch = collate_ner_batch(samples)
    assert set(batch) == {
        "ids", "langs", "splits", "tokens", "tags",
        "input_ids", "label_ids", "lengths", "mask",
    }
    assert batch["ids"] == [s["id"] for s in samples]
    assert batch["langs"] == ["fr", "en", "fr"]
    assert batch["splits"] == ["train"] * 3
    assert batch["lengths"].tolist() == [3, 7, 6]
    for field in ("input_ids", "label_ids", "lengths", "mask"):
        tensor = batch[field]
        assert tensor.device.type == "cpu"
        assert tensor.dtype == (torch.bool if field == "mask" else torch.long)
        assert tensor.shape == ((3,) if field == "lengths" else (3, 7))

    mask = batch["mask"]
    assert torch.equal(mask.sum(dim=1), batch["lengths"])
    assert mask.sum().item() == sum(s["length"] for s in samples) == 16
    for i, sample in enumerate(samples):
        length = sample["length"]
        assert batch["tokens"][i] == sample["tokens"]
        assert batch["tags"][i] == sample["tags"]
        assert mask[i].tolist() == [True] * length + [False] * (7 - length)
        for field in ("input_ids", "label_ids"):
            assert torch.equal(batch[field][i, mask[i]], sample[field])


def test_exact_right_padding_keeps_real_outside_labels(samples):
    batch = collate_ner_batch(samples)
    assert batch["input_ids"].tolist() == [
        [8, 23, 2, PAD_ID, PAD_ID, PAD_ID, PAD_ID],
        [9, 14, 26, 18, 13, 10, 2],
        [27, 11, 20, 4, 3, 2, PAD_ID],
    ]
    assert batch["label_ids"].tolist() == [
        [LABEL_TO_ID["O"]] * 3 + [LABEL_PAD_ID] * 4,
        [1, 2, 0, 0, 3, 4, 0],
        [1, 2, 0, 0, 5, 0, LABEL_PAD_ID],
    ]
    assert torch.equal(batch["input_ids"] == PAD_ID, ~batch["mask"])
    assert torch.equal(batch["label_ids"] == LABEL_PAD_ID, ~batch["mask"])


def test_single_sample_and_equal_lengths_keep_batch_dimension(train):
    for indices in ([2], [0, 4]):
        batch = collate_ner_batch(train[i] for i in indices)
        shape = (len(indices), train[indices[0]]["length"])
        assert batch["input_ids"].shape == batch["label_ids"].shape == shape
        assert batch["mask"].all()
        assert batch["lengths"].shape == (len(indices),)
        assert PAD_ID not in batch["input_ids"]
        assert LABEL_PAD_ID not in batch["label_ids"]


def test_maximum_is_local_to_each_batch(train):
    for indices, width in [([0, 1], 7), ([2, 5], 4), ([5, 0], 6)]:
        batch = collate_ner_batch([train[i] for i in indices])
        assert batch["input_ids"].shape == batch["label_ids"].shape == (2, width)
        assert batch["mask"].shape == (2, width)


def test_unknowns_are_real_tokens_in_validation_and_test(
    synthetic_val_records, synthetic_test_records, vocab
):
    original_ids = dict(vocab.token_to_id)
    for records in (synthetic_val_records, synthetic_test_records):
        batch = collate_ner_batch(NERDataset(records, vocab))
        unknown = batch["input_ids"] == UNK_ID
        assert unknown.any()
        assert batch["mask"][unknown].all()
        assert batch["tokens"] == [r["tokens"] for r in records]
        assert batch["splits"] == [r["split"] for r in records]
    assert vocab.token_to_id == original_ids


def test_irregular_bio_sequences_survive_next_to_padding(
    initial_i_record, invalid_entity_transition_record, vocab, train
):
    irregular = NERDataset([initial_i_record, invalid_entity_transition_record], vocab)
    batch = collate_ner_batch([irregular[0], train[2], irregular[1]])
    assert batch["tags"] == [
        initial_i_record["tags"], train[2]["tags"], invalid_entity_transition_record["tags"]
    ]
    assert batch["label_ids"].tolist() == [
        [2, 2, LABEL_PAD_ID], [0, 0, 0], [1, 4, LABEL_PAD_ID]
    ]
    assert batch["input_ids"][0].tolist() == [UNK_ID, vocab.get_id("Martin"), PAD_ID]
    assert batch["mask"][0].tolist() == [True, True, False]


def test_long_sentence_preserved_without_truncation(synthetic_train_records, vocab):
    short, long = synthetic_train_records[:2]
    long["tokens"] *= 100
    long["tags"] *= 100
    dataset = NERDataset([short, long], vocab)
    batch = collate_ner_batch(dataset)
    assert batch["lengths"].tolist() == [6, 700]
    assert batch["mask"].sum().item() == 706
    for field in ("input_ids", "label_ids"):
        assert batch[field].shape == (2, 700)
        assert torch.equal(batch[field][1], dataset[1][field])
    assert batch["tokens"][1] == long["tokens"]
    assert batch["tags"][1] == long["tags"]


def assert_samples_equal(actual, expected):
    for sample, original in zip(actual, expected, strict=True):
        assert sample.keys() == original.keys()
        for key, value in original.items():
            if isinstance(value, torch.Tensor):
                assert torch.equal(sample[key], value)
            else:
                assert sample[key] == value


@pytest.mark.parametrize("indices", [[2], [0, 4], [2, 3, 0]])
def test_batch_mutations_do_not_reach_samples_or_dataset(train, indices):
    samples = [train[i] for i in indices]
    original = deepcopy(samples)
    batch = collate_ner_batch(samples)
    assert_samples_equal(samples, original)
    for field in ("input_ids", "label_ids"):
        batch[field].fill_(-7)
    batch["lengths"].zero_()
    batch["mask"].zero_()
    for field in ("ids", "langs", "splits"):
        batch[field][0] = "changed"
    batch["tokens"][0].clear()
    batch["tags"][0][0] = "changed"
    assert_samples_equal(samples, original)
    assert_samples_equal([train[i] for i in indices], original)


def test_packed_sequence_round_trip_preserves_unsorted_rows(samples):
    batch = collate_ner_batch(samples)
    packed = pack_padded_sequence(
        batch["input_ids"], batch["lengths"], batch_first=True, enforce_sorted=False
    )
    assert packed.data.numel() == batch["mask"].sum().item()
    restored, lengths = pad_packed_sequence(packed, batch_first=True, padding_value=PAD_ID)
    assert torch.equal(lengths, batch["lengths"])
    assert torch.equal(restored, batch["input_ids"])


def test_cross_entropy_ignores_only_padding(samples):
    batch = collate_ner_batch(samples)
    labels, mask = batch["label_ids"], batch["mask"]
    logits = torch.arange(labels.numel() * NUM_CLASSES, dtype=torch.float32)
    logits = (logits % 13).reshape(*labels.shape, NUM_CLASSES)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=LABEL_PAD_ID)
    loss = criterion(logits.transpose(1, 2), labels)
    real_only = criterion(logits[mask], labels[mask])
    torch.testing.assert_close(loss, real_only)
    logits[~mask] = 0
    torch.testing.assert_close(criterion(logits.transpose(1, 2), labels), loss)
    logits[0, 0, LABEL_TO_ID["O"]] = 100
    assert criterion(logits.transpose(1, 2), labels) < loss


def test_empty_batch():
    with pytest.raises(ValueError, match="empty batch"):
        collate_ner_batch([])


def test_invalid_sample_type(train):
    with pytest.raises(TypeError, match="Sample 1.*mapping"):
        collate_ner_batch([train[0], None])


@pytest.mark.parametrize(
    "field", ["id", "lang", "split", "tokens", "tags", "input_ids", "label_ids", "length"]
)
def test_missing_required_field(samples, field):
    del samples[1][field]
    with pytest.raises(ValueError, match=f"Sample 1.*{field}"):
        collate_ner_batch(samples)


@pytest.mark.parametrize("field", ["input_ids", "label_ids"])
@pytest.mark.parametrize(
    ("malform", "error"),
    [
        (lambda t: t.tolist(), TypeError),
        (lambda t: t.int(), TypeError),
        (lambda t: t.float(), TypeError),
        (lambda t: t[0], ValueError),
        (lambda t: t.unsqueeze(0), ValueError),
        (lambda t: t[:0], ValueError),
        (lambda t: t[:-1], ValueError),
        (lambda t: t.to("meta"), ValueError),
    ],
)
def test_invalid_encoded_tensors(samples, field, malform, error):
    samples[0][field] = malform(samples[0][field])
    with pytest.raises(error, match=f"Sample 0.*{field}"):
        collate_ner_batch(samples)


@pytest.mark.parametrize("length", [0, -1, 2, 4, 3.0, True, "3"])
def test_invalid_or_inconsistent_declared_length(samples, length):
    samples[0]["length"] = length
    with pytest.raises(ValueError, match="Sample 0.*length"):
        collate_ner_batch(samples)


@pytest.mark.parametrize("field", ["tokens", "tags"])
@pytest.mark.parametrize("value", [[], ["short"], "abc", ["a", "b", None]])
def test_bad_metadata_sequences(samples, field, value):
    samples[0][field] = value
    with pytest.raises((ValueError, TypeError), match=f"Sample 0.*{field}"):
        collate_ner_batch(samples)


@pytest.mark.parametrize("field", ["id", "lang", "split"])
def test_bad_metadata_types(samples, field):
    samples[0][field] = None
    with pytest.raises(ValueError, match=f"Sample 0.*{field}"):
        collate_ner_batch(samples)


@pytest.mark.parametrize(
    ("field", "bad_id"),
    [
        ("input_ids", PAD_ID),
        ("input_ids", -1),
        ("label_ids", LABEL_PAD_ID),
        ("label_ids", -1),
        ("label_ids", NUM_CLASSES),
    ],
)
def test_preexisting_padding_and_invalid_ids(samples, field, bad_id):
    samples[1][field][2] = bad_id
    with pytest.raises(ValueError, match=f"Sample 1.*{field}"):
        collate_ner_batch(samples)


def test_rejects_mixed_partitions(train, synthetic_val_records, vocab):
    val = NERDataset(synthetic_val_records, vocab)
    with pytest.raises(ValueError, match="Sample 1.*split"):
        collate_ner_batch([train[0], val[0]])

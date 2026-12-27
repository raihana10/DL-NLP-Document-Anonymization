"""Sentence-level Dataset checks using the synthetic bilingual fixtures."""

from copy import deepcopy
import pickle

import pytest
import torch
from torch.utils.data import Dataset

from discreta.data.dataset import NERDataset, validate_sentence_record
from discreta.data.labels import ID_TO_LABEL, LABEL_PAD_ID, LABEL_TO_ID, encode_labels
from discreta.data.vocabulary import PAD_ID, PAD_TOKEN, UNK_ID, UNK_TOKEN, Vocabulary


@pytest.fixture
def vocab(synthetic_train_records):
    return Vocabulary.build(synthetic_train_records)


def assert_sample(sample, record, vocab):
    assert set(sample) == {
        "id", "lang", "split", "tokens", "tags", "input_ids", "label_ids", "length"
    }
    for field in ("id", "lang", "split", "tokens", "tags"):
        assert sample[field] == record[field]
    length = len(record["tokens"])
    assert type(sample["length"]) is int
    assert sample["length"] == length
    for field in ("input_ids", "label_ids"):
        tensor = sample[field]
        assert isinstance(tensor, torch.Tensor)
        assert tensor.dtype == torch.long
        assert tensor.device.type == "cpu"
        assert tensor.shape == (length,)
    assert sample["input_ids"].tolist() == vocab.encode(record["tokens"])
    assert sample["label_ids"].tolist() == encode_labels(record["tags"])
    assert PAD_ID not in sample["input_ids"]
    assert LABEL_PAD_ID not in sample["label_ids"]


def test_bilingual_training_samples_in_source_order(synthetic_train_records, vocab):
    dataset = NERDataset(iter(synthetic_train_records), vocab)
    assert isinstance(dataset, Dataset)
    assert len(dataset) == 6
    assert [sample["length"] for sample in dataset] == [6, 7, 3, 7, 6, 4]
    for i, record in enumerate(synthetic_train_records):
        assert_sample(dataset[i], record, vocab)
    assert dataset[0]["input_ids"].tolist() == [27, 11, 20, 4, 3, 2]
    assert dataset[0]["label_ids"].tolist() == [1, 2, 0, 0, 5, 0]
    assert dataset[3]["input_ids"].tolist() == [9, 14, 26, 18, 13, 10, 2]
    assert dataset[3]["label_ids"].tolist() == [1, 2, 0, 0, 3, 4, 0]
    assert dataset[2]["label_ids"].tolist() == [0, 0, 0]


def test_three_partitions_share_one_unchanged_vocabulary_and_label_space(
    vocab, synthetic_train_records, synthetic_val_records, synthetic_test_records
):
    token_ids, counts = dict(vocab.token_to_id), dict(vocab.frequencies)
    labels, inverse = dict(LABEL_TO_ID), dict(ID_TO_LABEL)
    train = NERDataset(synthetic_train_records, vocab)
    val = NERDataset(synthetic_val_records, vocab)
    test = NERDataset(synthetic_test_records, vocab)
    assert (len(train), len(val), len(test)) == (6, 2, 2)
    for dataset, records in ((val, synthetic_val_records), (test, synthetic_test_records)):
        for i, record in enumerate(records):
            sample = dataset[i]
            assert_sample(sample, record, vocab)
            ids = sample["input_ids"].tolist()
            assert UNK_ID in ids
            for token, index in zip(sample["tokens"], ids, strict=True):
                assert index == token_ids.get(token, UNK_ID)
    assert val[0]["tokens"] == ["Zoé", "visite", "Tétouan", "."]
    assert val[0]["input_ids"].tolist() == [UNK_ID, UNK_ID, UNK_ID, 2]
    assert test[1]["tokens"][0] == "Alice"
    assert test[1]["input_ids"].tolist() == [UNK_ID, UNK_ID, 13, 10, 2]
    assert len(vocab) == len(token_ids)
    assert vocab.token_to_id == token_ids and vocab.frequencies == counts
    assert LABEL_TO_ID == labels and ID_TO_LABEL == inverse


def test_long_sentence_is_never_truncated(synthetic_train_records, vocab):
    record = synthetic_train_records[0]
    record["tokens"] *= 100
    record["tags"] *= 100
    sample = NERDataset([record], vocab, strict_bio=True)[0]
    assert sample["length"] == 600
    assert_sample(sample, record, vocab)


@pytest.mark.parametrize("record", [None, 42, "sentence", [], ("Aya", "O")])
def test_invalid_record_types_include_position(vocab, record):
    with pytest.raises(ValueError, match="index 0.*mapping"):
        NERDataset([record], vocab)


@pytest.mark.parametrize("field", ["id", "lang", "split", "tokens", "tags"])
def test_missing_fields_identify_record_and_field(synthetic_train_records, vocab, field):
    record = synthetic_train_records[1]
    del record[field]
    with pytest.raises(ValueError, match=f"index 1.*{field}"):
        NERDataset(synthetic_train_records, vocab)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("id", ""), ("id", "  "), ("id", 3),
        ("lang", None), ("lang", ["fr"]),
        ("split", "validation"), ("split", None), ("split", ["test"]),
        ("tokens", "Élodie"), ("tokens", ("Élodie",)), ("tokens", None),
        ("tags", "B-PER"), ("tags", ("B-PER",)), ("tags", None), ("tags", []),
    ],
)
def test_invalid_field_values(synthetic_train_records, field, value):
    record = {**synthetic_train_records[0], field: value}
    with pytest.raises(ValueError, match=field):
        validate_sentence_record(record)


@pytest.mark.parametrize(
    ("fixture", "field"),
    [
        ("mismatched_lengths_record", "tokens.*tags"),
        ("unknown_label_record", "tags.*I-NAME"),
        ("empty_sentence_record", "tokens"),
        ("empty_token_record", "tokens"),
        ("unsupported_language_record", "lang"),
        ("missing_tags_record", "tags"),
    ],
)
def test_structural_errors_rejected_without_changes(request, vocab, fixture, field):
    record = request.getfixturevalue(fixture)
    original = deepcopy(record)
    with pytest.raises(ValueError, match=f"{record['id']}.*{field}"):
        NERDataset([record], vocab)
    assert record == original


@pytest.mark.parametrize("token", [PAD_TOKEN, UNK_TOKEN, "  ", None, 7, []])
def test_bad_token_identifies_its_position(synthetic_val_records, vocab, token):
    record = synthetic_val_records[0]
    record["tokens"][2] = token
    with pytest.raises(ValueError, match=rf"{record['id']}.*tokens\[2\]"):
        NERDataset([record], vocab)


@pytest.mark.parametrize("tag", [None, 1, [], "B-OTHER"])
def test_bad_tag_identifies_its_position(synthetic_train_records, vocab, tag):
    record = synthetic_train_records[0]
    record["tags"][2] = tag
    with pytest.raises(ValueError, match=f"{record['id']}.*tags.*position 2"):
        NERDataset([record], vocab)


def test_duplicate_ids_rejected_across_languages(synthetic_train_records, vocab):
    first, second = synthetic_train_records[0], synthetic_train_records[3]
    second["id"] = first["id"]
    with pytest.raises(ValueError, match=f"duplicate record id.*{first['id']}"):
        NERDataset([first, second], vocab)


@pytest.mark.parametrize("splits", [("train", "val"), ("val", "test"), ("test", "train")])
def test_mixed_splits_rejected(synthetic_train_records, vocab, splits):
    first, second = synthetic_train_records[:2]
    first["split"], second["split"] = splits
    with pytest.raises(ValueError, match=f"{second['id']}.*split.*{splits[1]}.*{splits[0]}"):
        NERDataset([first, second], vocab)


def test_default_preserves_irregular_annotations_whether_or_not_strict_would_fail(
    initial_i_record, invalid_entity_transition_record, vocab
):
    records = [initial_i_record, invalid_entity_transition_record]
    dataset = NERDataset(records, vocab)
    for i, record in enumerate(records):
        assert_sample(dataset[i], record, vocab)
    assert dataset[0]["label_ids"].tolist() == [2, 2]
    assert dataset[1]["label_ids"].tolist() == [1, 4]


@pytest.mark.parametrize(
    ("tags", "bad_index"),
    [
        (["I-PER"], 0),
        (["O", "I-LOC"], 1),
        (["B-PER", "I-ORG"], 1),
        (["B-MISC", "I-MISC", "I-LOC"], 2),
    ],
)
def test_strict_iob2_rejects_invalid_transitions_without_repair(
    synthetic_train_records, vocab, tags, bad_index
):
    record = {**synthetic_train_records[0], "tokens": ["word"] * len(tags), "tags": tags}
    original = deepcopy(record)
    assert_sample(NERDataset([record], vocab)[0], record, vocab)
    with pytest.raises(ValueError, match=rf"{record['id']}.*tags\[{bad_index}\].*IOB2"):
        NERDataset([record], vocab, strict_bio=True)
    assert record == original


def test_strict_accepts_all_valid_entities_and_continuations(synthetic_train_records, vocab):
    dataset = NERDataset(synthetic_train_records, vocab, strict_bio=True)
    for i, record in enumerate(synthetic_train_records):
        assert_sample(dataset[i], record, vocab)
    record = synthetic_train_records[0]
    record["tags"] = ["B-PER", "I-PER", "I-PER", "B-ORG", "B-ORG", "O"]
    assert validate_sentence_record(record, strict_bio=True) == [1, 2, 2, 3, 3, 0]


def test_source_and_returned_samples_cannot_change_dataset(synthetic_train_records, vocab):
    original = deepcopy(synthetic_train_records)
    dataset = NERDataset(synthetic_train_records, vocab)
    assert synthetic_train_records == original
    synthetic_train_records[0]["tokens"][0] = "Changed"
    synthetic_train_records[0]["tags"].clear()
    synthetic_train_records[0]["id"] = "Changed"
    synthetic_train_records.clear()
    assert len(dataset) == len(original)
    assert_sample(dataset[0], original[0], vocab)

    sample = dataset[0]
    sample["id"] = "Changed"
    sample["tokens"].clear()
    sample["tags"][0] = "O"
    sample["input_ids"].zero_()
    sample["label_ids"].fill_(LABEL_PAD_ID)
    assert_sample(dataset[0], original[0], vocab)


def test_preencoded_dataset_pickles_without_vocabulary(synthetic_train_records, vocab, monkeypatch):
    dataset = NERDataset(synthetic_train_records, vocab)
    restored = pickle.loads(pickle.dumps(dataset))
    with monkeypatch.context() as patch:
        patch.setattr(Vocabulary, "encode", lambda *_: pytest.fail("Repeated token encoding"))
        first = dataset[0]
        second = restored[0]
    assert_sample(first, synthetic_train_records[0], vocab)
    assert_sample(second, synthetic_train_records[0], vocab)


@pytest.mark.parametrize("index", [-1, 6, 100])
def test_out_of_range_indices(synthetic_train_records, vocab, index):
    dataset = NERDataset(synthetic_train_records, vocab)
    with pytest.raises(IndexError, match="out of range"):
        dataset[index]


def test_requires_existing_vocabulary(synthetic_train_records):
    with pytest.raises(TypeError, match="Vocabulary"):
        NERDataset(synthetic_train_records, None)

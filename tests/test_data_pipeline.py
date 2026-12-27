"""End-to-end checks on invented sentences only, with no model or corpus files."""

import hashlib
import json
import pickle
from collections import Counter
from copy import deepcopy

import pytest
import torch
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from discreta.data.dataloaders import (
    DataLoaderConfig,
    build_dataloader,
    build_dataloaders,
    validate_vocabulary_compatibility,
)
from discreta.data.dataset import NERDataset
from discreta.data.labels import LABEL_PAD_ID, LABEL_TO_ID, NUM_CLASSES, decode_labels
from discreta.data.vocabulary import PAD_ID, UNK_ID, Vocabulary


@pytest.fixture
def records(synthetic_train_records, synthetic_val_records, synthetic_test_records):
    return {
        "train": synthetic_train_records,
        "val": synthetic_val_records,
        "test": synthetic_test_records,
    }


def make_loaders(records, vocab, **settings):
    return build_dataloaders(
        NERDataset(records["train"], vocab),
        NERDataset(records["val"], vocab),
        NERDataset(records["test"], vocab),
        DataLoaderConfig(**settings),
    )


def assert_identical(left, right):
    """Compare encoded samples or batches, including row order and metadata."""
    assert left.keys() == right.keys()
    for field, value in left.items():
        if isinstance(value, torch.Tensor):
            assert value.dtype == right[field].dtype
            assert value.device == right[field].device
            assert torch.equal(value, right[field])
        else:
            assert value == right[field]


def test_default_pipeline_recovers_every_record_and_keeps_training_counts(records):
    originals = deepcopy(records)
    vocab = Vocabulary.build(records["train"])
    counts = Counter(t for r in records["train"] for t in r["tokens"])
    mapping = dict(vocab.token_to_id)
    assert vocab.frequencies == counts
    assert set(mapping.values()) == set(range(len(counts) + 2))
    assert mapping["<PAD>"] == PAD_ID == 0
    assert UNK_ID == 1 and LABEL_PAD_ID == -100
    assert counts["Rabat"] == 2
    loaders = make_loaders(records, vocab)
    classes, shared_ids = set(), {}
    for split, loader in loaders.items():
        source = {record["id"]: record for record in originals[split]}
        for _ in range(2):
            seen = []
            for batch in loader:
                assert set(batch) == {
                    "ids", "langs", "splits", "tokens", "tags",
                    "input_ids", "label_ids", "lengths", "mask",
                }
                seen.extend(batch["ids"])
                for i, identifier in enumerate(batch["ids"]):
                    record = source[identifier]
                    tokens = record["tokens"]
                    assert batch["splits"][i] == split == record["split"]
                    assert batch["langs"][i] == record["lang"]
                    assert batch["tokens"][i] == tokens
                    assert batch["tags"][i] == record["tags"]
                    mask = batch["mask"][i]
                    assert batch["lengths"][i].item() == mask.sum().item() == len(tokens)
                    ids = batch["input_ids"][i, mask].tolist()
                    labels = batch["label_ids"][i, mask].tolist()
                    assert decode_labels(labels) == record["tags"]
                    if split == "train":
                        classes.update(labels)
                        if "Rabat" in tokens:
                            shared_ids[record["lang"]] = ids[tokens.index("Rabat")]
                    else:
                        assert UNK_ID in ids
                    for token, index in zip(tokens, ids, strict=True):
                        if token in counts:
                            assert vocab.get_token(index) == token
                        else:
                            assert token not in vocab and index == UNK_ID
            assert Counter(seen) == Counter(source.keys())
            assert len(vocab) == len(mapping)
            assert vocab.token_to_id == mapping and vocab.frequencies == counts
    assert classes == set(range(NUM_CLASSES)) and NUM_CLASSES == 9
    assert shared_ids == {"fr": mapping["Rabat"], "en": mapping["Rabat"]}
    assert "Zoé" not in vocab and "Alice" not in vocab
    assert records == originals


def test_restored_mappings_reproduce_independent_datasets_and_batches(records, tmp_path):
    vocab = Vocabulary.build(records["train"])
    path = tmp_path / "training-vocab.json"
    vocab.save(path)
    copies = {split: Vocabulary.load(path) for split in records}
    assert all(copy.token_to_id == vocab.token_to_id for copy in copies.values())
    original = make_loaders(records, vocab, batch_size=4)
    restored = build_dataloaders(
        NERDataset(records["train"], copies["train"]),
        NERDataset(records["val"], copies["val"]),
        NERDataset(records["test"], copies["test"]),
        DataLoaderConfig(batch_size=4),
    )
    for split in records:
        for a, b in zip(original[split].dataset, restored[split].dataset, strict=True):
            assert_identical(a, b)
        for a, b in zip(original[split], restored[split], strict=True):
            assert_identical(a, b)


def test_reconstructed_pipelines_match_for_three_epochs_with_interleaved_evaluation(records):
    records["train"] = [
        {**r, "id": f"{r['id']}-{i}"} for i in range(8) for r in records["train"]
    ]
    replica = deepcopy(records)
    first_vocab = Vocabulary.build(records["train"])
    second_vocab = Vocabulary.build(replica["train"])
    assert first_vocab.token_to_id == second_vocab.token_to_id
    first = make_loaders(records, first_vocab, batch_size=7)
    second = make_loaders(replica, second_vocab, batch_size=7)
    generators = [loader.generator for group in (first, second) for loader in group.values()]
    assert len({id(generator) for generator in generators}) == 6
    for split in records:
        for a, b in zip(first[split].dataset, second[split].dataset, strict=True):
            assert_identical(a, b)

    orders = []
    for _ in range(3):
        order = []
        for a, b in zip(first["train"], second["train"], strict=True):
            assert_identical(a, b)
            order.extend(a["ids"])
        assert Counter(order) == Counter(r["id"] for r in records["train"])
        orders.append(tuple(order))

        # Only the first pipeline evaluates between epochs.
        state = first["train"].generator.get_state()
        for split in ("val", "test"):
            ids = [key for batch in first[split] for key in batch["ids"]]
            assert ids == [r["id"] for r in records[split]]
            assert torch.equal(first["train"].generator.get_state(), state)
    assert len(set(orders)) == 3
    for split, loader in first.items():
        for a, b in zip(loader.dataset, second[split].dataset, strict=True):
            assert_identical(a, b)


def test_irregular_annotations_survive_encoding_padding_and_masking(
    records, initial_i_record, invalid_entity_transition_record
):
    records["train"].extend([initial_i_record, invalid_entity_transition_record])
    vocab = Vocabulary.build(records["train"])
    batch = next(iter(make_loaders(records, vocab)["train"]))
    for record in (initial_i_record, invalid_entity_transition_record):
        row = batch["ids"].index(record["id"])
        mask = batch["mask"][row]
        assert (~mask).any()
        assert batch["tags"][row] == record["tags"]
        assert decode_labels(batch["label_ids"][row, mask].tolist()) == record["tags"]


def test_padded_batches_work_with_embedding_packing_loss_and_prediction_recovery(records):
    # Two unsorted bilingual batches with different widths and unknown words.
    records["val"].extend([
        {"id": "short", "lang": "fr", "split": "val", "tokens": ["Pluie"], "tags": ["O"]},
        {"id": "long", "lang": "en", "split": "val",
         "tokens": ["John", "visits", "New", "York", "."],
         "tags": ["B-PER", "O", "B-LOC", "I-LOC", "O"]},
    ])
    vocab = Vocabulary.build(records["train"])
    first, batch = make_loaders(records, vocab, batch_size=2)["val"]
    assert first["input_ids"].shape == (2, 4)
    assert batch["input_ids"].shape == (2, 5)
    lengths, mask = batch["lengths"], batch["mask"]
    assert lengths.tolist() == [1, 5] and lengths.device.type == "cpu"
    assert batch["input_ids"][0, 0] == UNK_ID and mask[0, 0]
    assert torch.equal(batch["input_ids"] == PAD_ID, ~mask)
    assert torch.equal(batch["label_ids"] == LABEL_PAD_ID, ~mask)

    weights = torch.arange(len(vocab) * 4, dtype=torch.float32).reshape(len(vocab), 4)
    weights[PAD_ID].zero_()
    embedding = torch.nn.Embedding.from_pretrained(weights, padding_idx=PAD_ID)
    embedded = embedding(batch["input_ids"])
    assert embedded.shape == (2, 5, 4)
    assert torch.count_nonzero(embedded[~mask]) == 0
    packed = pack_padded_sequence(embedded, lengths, batch_first=True, enforce_sorted=False)
    restored, restored_lengths = pad_packed_sequence(packed, batch_first=True)
    assert torch.equal(restored, embedded)
    assert torch.equal(restored_lengths, lengths)

    labels = batch["label_ids"]
    logits = torch.zeros(*labels.shape, NUM_CLASSES)
    # Give each real token a deterministic predicted class, including O.
    logits[mask] = torch.nn.functional.one_hot(labels[mask], NUM_CLASSES).float()
    criterion = torch.nn.CrossEntropyLoss(ignore_index=LABEL_PAD_ID)
    loss = criterion(logits.transpose(1, 2), labels)
    torch.testing.assert_close(loss, criterion(logits[mask], labels[mask]))
    logits[~mask] = torch.arange(NUM_CLASSES, dtype=logits.dtype) * 10
    torch.testing.assert_close(criterion(logits.transpose(1, 2), labels), loss)
    predictions = logits.argmax(dim=-1)
    recovered = [
        (lang, decode_labels(row[keep].tolist()))
        for lang, row, keep in zip(batch["langs"], predictions, mask, strict=True)
    ]
    assert recovered == [(r["lang"], r["tags"]) for r in records["val"][2:]]
    logits[0, 0, LABEL_TO_ID["O"]] = -10
    assert criterion(logits.transpose(1, 2), labels) > loss


@pytest.mark.parametrize(
    ("size", "drop", "expected"),
    [(8, False, [6]), (6, True, [6]), (4, True, [4]), (4, False, [4, 2])],
)
def test_final_batch_policy_across_partitions(records, size, drop, expected):
    vocab = Vocabulary.build(records["train"])
    loaders = make_loaders(records, vocab, batch_size=size, drop_last=drop)
    assert [len(b["ids"]) for b in loaders["train"]] == expected
    for split in ("val", "test"):
        ids = [key for batch in loaders[split] for key in batch["ids"]]
        assert ids == [r["id"] for r in records[split]]


class TestVocabularyCompatibility:
    def test_digest_includes_special_tokens_and_exact_utf8_boundaries(self):
        vocab = Vocabulary({"Élodie": 2, "a|b": 1})
        expected = '["<PAD>","<UNK>","Élodie","a|b"]'.encode("utf-8")
        assert vocab.fingerprint == hashlib.sha256(expected).hexdigest()
        # Simple delimiter joining would confuse these two ordered mappings.
        assert vocab.fingerprint != Vocabulary({"Élodie|a": 2, "b": 1}).fingerprint

    def test_read_only_fingerprint_survives_dataset_pickling(self, records):
        vocab = Vocabulary.build(records["train"])
        dataset = NERDataset(records["train"], vocab)
        with pytest.raises(AttributeError):
            vocab.fingerprint = "changed"
        with pytest.raises(AttributeError):
            dataset.vocabulary_fingerprint = "changed"
        restored = pickle.loads(pickle.dumps(dataset))
        assert restored.vocabulary_fingerprint == dataset.vocabulary_fingerprint == vocab.fingerprint
        assert_identical(restored[0], dataset[0])

    @pytest.mark.parametrize("source", ["shared", "rebuilt", "restored"])
    def test_equivalent_mappings_accepted(self, records, tmp_path, source):
        train_vocab = Vocabulary.build(records["train"])
        if source == "shared":
            val_vocab = test_vocab = train_vocab
        elif source == "rebuilt":
            # Different counts and thresholds yield exactly the same ID ordering.
            val_vocab = Vocabulary.build(reversed(records["train"]))
            test_vocab = Vocabulary({k: 2 * n for k, n in train_vocab.frequencies.items()}, 2)
        else:
            path = tmp_path / "vocabulary.json"
            train_vocab.save(path)
            artifact = json.loads(path.read_text(encoding="utf-8"))
            assert artifact["format_version"] == 1
            assert set(artifact) == {"format_version", "min_freq", "frequencies", "token_to_id"}
            val_vocab = Vocabulary.load(path)
            test_vocab = Vocabulary.load(path)
        assert train_vocab.fingerprint == val_vocab.fingerprint == test_vocab.fingerprint
        loaders = build_dataloaders(
            NERDataset(records["train"], train_vocab),
            NERDataset(records["val"], val_vocab),
            NERDataset(records["test"], test_vocab),
        )
        assert next(iter(loaders["val"]))["input_ids"][1, 0] == train_vocab.get_id("John")

    @pytest.mark.parametrize("split", ["val", "test"])
    @pytest.mark.parametrize("same_size", [True, False])
    def test_rejects_incompatible_mapping(self, records, split, same_size):
        vocab = Vocabulary.build(records["train"])
        if same_size:
            extra = {
                "id": "extra", "lang": "en", "split": "train",
                "tokens": ["John"] * 7, "tags": ["B-PER"] * 7,
            }
            other = Vocabulary.build([*records["train"], extra])
            assert len(other) == len(vocab) == 28
            assert vocab.get_id("John") == 9
            assert other.get_id("John") == vocab.get_id(".") == 2
        else:
            other = Vocabulary.build(records["train"], min_freq=2)
            assert len(other) != len(vocab)
        assert other.fingerprint != vocab.fingerprint
        datasets = {
            name: NERDataset(rows, other if name == split else vocab)
            for name, rows in records.items()
        }
        with pytest.raises(ValueError, match=f"Incompatible vocabulary mapping for {split}"):
            build_dataloaders(datasets["train"], datasets["val"], datasets["test"])

    def test_train_and_val_without_test_partition(self, synthetic_train_records, synthetic_val_records):
        vocab = Vocabulary.build(synthetic_train_records)
        train = NERDataset(synthetic_train_records, vocab)
        val = NERDataset(synthetic_val_records, vocab)
        validate_vocabulary_compatibility(train, val)
        assert len(build_dataloader(train, "train")) == len(build_dataloader(val, "val")) == 1
        incompatible = Vocabulary.build(synthetic_train_records, min_freq=2)
        with pytest.raises(ValueError, match="Incompatible vocabulary mapping for val"):
            validate_vocabulary_compatibility(train, NERDataset(synthetic_val_records, incompatible))


class TestZeroBatchGuard:
    @pytest.mark.parametrize("combined", [False, True])
    def test_drop_last_cannot_discard_all_training_records(self, records, combined):
        vocab = Vocabulary.build(records["train"])
        config = DataLoaderConfig(batch_size=8, drop_last=True)
        with pytest.raises(ValueError, match="zero training batches.*Reduce batch_size.*drop_last=False"):
            if combined:
                make_loaders(records, vocab, batch_size=8, drop_last=True)
            else:
                build_dataloader(NERDataset(records["train"], vocab), "train", config)

    @pytest.mark.parametrize("split", ["val", "test"])
    def test_small_held_out_partitions_still_yield_all_records(self, records, split):
        dataset = NERDataset(records[split], Vocabulary.build(records["train"]))
        loader = build_dataloader(dataset, split, DataLoaderConfig(batch_size=8, drop_last=True))
        assert [i for batch in loader for i in batch["ids"]] == [r["id"] for r in records[split]]

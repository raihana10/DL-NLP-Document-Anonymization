"""DataLoader integration tests with synthetic bilingual sentences only."""

import random
from collections import Counter
from dataclasses import FrozenInstanceError
from math import ceil

import pytest
import torch
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler

from discreta.data.collate import collate_ner_batch
from discreta.data.dataloaders import DataLoaderConfig, build_dataloader, build_dataloaders
from discreta.data.dataset import NERDataset
from discreta.data.labels import LABEL_PAD_ID
from discreta.data.vocabulary import PAD_ID, UNK_ID, Vocabulary


@pytest.fixture
def vocab(synthetic_train_records):
    return Vocabulary.build(synthetic_train_records)


@pytest.fixture
def datasets(vocab, synthetic_train_records, synthetic_val_records, synthetic_test_records):
    return {
        "train": NERDataset(synthetic_train_records, vocab),
        "val": NERDataset(synthetic_val_records, vocab),
        "test": NERDataset(synthetic_test_records, vocab),
    }


@pytest.fixture
def large_train(synthetic_train_records, vocab):
    # Distinct IDs for 48 sentences make accidental permutation matches unlikely.
    records = [
        {**record, "id": f"{record['id']}-{repeat}"}
        for repeat in range(8)
        for record in synthetic_train_records
    ]
    return NERDataset(records, vocab)


def epoch_ids(loader):
    return [identifier for batch in loader for identifier in batch["ids"]]


def test_default_configuration_and_loader_roles(datasets):
    config = DataLoaderConfig()
    assert (config.batch_size, config.num_workers, config.seed) == (32, 0, 42)
    assert config.pin_memory is False and config.drop_last is False
    with pytest.raises(FrozenInstanceError):
        config.seed = 9

    loaders = build_dataloaders(datasets["train"], datasets["val"], datasets["test"])
    assert set(loaders) == {"train", "val", "test"}
    for split, loader in loaders.items():
        assert isinstance(loader, DataLoader)
        assert loader.dataset is datasets[split]
        assert loader.collate_fn is collate_ner_batch
        assert loader.batch_size == 32 and loader.num_workers == 0
        assert loader.pin_memory is False and loader.drop_last is False
        assert loader.generator.initial_seed() == 42
        assert isinstance(loader.sampler, RandomSampler if split == "train" else SequentialSampler)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("batch_size", 0), ("batch_size", -2), ("batch_size", True),
        ("batch_size", 2.0), ("batch_size", None),
        ("num_workers", -1), ("num_workers", False), ("num_workers", 1.5),
        ("num_workers", "2"), ("seed", -1), ("seed", 2**64),
        ("seed", True), ("seed", 42.0), ("seed", "42"),
        ("pin_memory", 1), ("pin_memory", None), ("drop_last", 0), ("drop_last", "no"),
    ],
)
def test_invalid_configuration(field, value):
    with pytest.raises((TypeError, ValueError), match=field):
        DataLoaderConfig(**{field: value})


@pytest.mark.parametrize("seed", [0, 2**64 - 1])
def test_seed_boundaries(datasets, seed):
    loader = build_dataloader(datasets["val"], "val", DataLoaderConfig(seed=seed))
    assert loader.generator.initial_seed() == seed


def test_invalid_config_object(datasets):
    with pytest.raises(TypeError, match="DataLoaderConfig"):
        build_dataloader(datasets["train"], "train", {"seed": 42})


@pytest.mark.parametrize("dataset", [None, [], "train", object()])
def test_rejects_invalid_dataset_types(dataset):
    with pytest.raises(TypeError, match="NERDataset"):
        build_dataloader(dataset, "train")


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_rejects_empty_partition(vocab, split):
    with pytest.raises(ValueError, match=f"{split}.*empty"):
        build_dataloader(NERDataset([], vocab), split)


@pytest.mark.parametrize("split", ["validation", "dev", None])
def test_rejects_invalid_split_names(datasets, split):
    with pytest.raises(ValueError, match="split"):
        build_dataloader(datasets["train"], split)


@pytest.mark.parametrize(
    ("actual", "expected"),
    [("train", "val"), ("train", "test"), ("val", "train"),
     ("val", "test"), ("test", "train"), ("test", "val")],
)
def test_rejects_misassigned_partitions(datasets, actual, expected):
    with pytest.raises(ValueError, match=f"split.*{expected}.*{actual}"):
        build_dataloader(datasets[actual], expected)


def test_combined_builder_rejects_swapped_validation_and_test(datasets):
    with pytest.raises(ValueError, match="val.*test"):
        build_dataloaders(datasets["train"], datasets["test"], datasets["val"])


def test_construction_reads_at_most_one_sample(monkeypatch, large_train):
    calls = []
    original_getitem = NERDataset.__getitem__

    def track_read(dataset, index):
        calls.append(index)
        return original_getitem(dataset, index)

    monkeypatch.setattr(NERDataset, "__getitem__", track_read)
    build_dataloader(large_train, "train")
    assert len(calls) <= 1


@pytest.mark.parametrize("batch_size", [1, 2, 4, 5, 6, 32])
def test_batch_counts_and_complete_coverage(datasets, batch_size):
    config = DataLoaderConfig(batch_size=batch_size)
    loaders = build_dataloaders(datasets["train"], datasets["val"], datasets["test"], config)
    for split, loader in loaders.items():
        expected = [sample["id"] for sample in datasets[split]]
        batches = list(loader)
        assert len(loader) == len(batches) == ceil(len(expected) / batch_size)
        assert [len(b["ids"]) for b in batches] == [
            min(batch_size, len(expected) - start)
            for start in range(0, len(expected), batch_size)
        ]
        assert Counter(i for batch in batches for i in batch["ids"]) == Counter(expected)


def test_explicit_drop_last_only_applies_to_training(datasets):
    config = DataLoaderConfig(batch_size=4, drop_last=True)
    loaders = build_dataloaders(datasets["train"], datasets["val"], datasets["test"], config)
    assert len(epoch_ids(loaders["train"])) == 4
    for split in ("val", "test"):
        assert not loaders[split].drop_last
        assert len(epoch_ids(loaders[split])) == 2


def test_corresponding_epochs_reproduce_shuffle_and_cover_every_id(large_train):
    config = DataLoaderConfig(batch_size=7, seed=123)
    first = build_dataloader(large_train, "train", config)
    replay = build_dataloader(large_train, "train", config)
    other = build_dataloader(large_train, "train", DataLoaderConfig(batch_size=7, seed=124))
    original = [sample["id"] for sample in large_train]
    previous = original
    for _ in range(3):
        order = epoch_ids(first)
        assert order == epoch_ids(replay)
        assert order != epoch_ids(other)
        assert order != previous
        assert len(order) == len(set(order)) == 48
        assert Counter(order) == Counter(original)
        previous = order


def test_evaluation_iteration_is_ordered_and_independent(large_train, datasets):
    config = DataLoaderConfig(batch_size=5)
    loaders = build_dataloaders(large_train, datasets["val"], datasets["test"], config)
    control = build_dataloader(large_train, "train", config)
    assert len({id(loader.generator) for loader in loaders.values()}) == 3
    for _ in range(3):
        assert epoch_ids(loaders["train"]) == epoch_ids(control)
        for split in ("val", "test"):
            untouched = {
                name: loader.generator.get_state()
                for name, loader in loaders.items() if name != split
            }
            assert epoch_ids(loaders[split]) == [sample["id"] for sample in datasets[split]]
            for name, state in untouched.items():
                assert torch.equal(loaders[name].generator.get_state(), state)


def test_loaders_do_not_advance_global_rngs(datasets):
    torch_state = torch.get_rng_state()
    python_state = random.getstate()
    loaders = build_dataloaders(datasets["train"], datasets["val"], datasets["test"])
    for loader in loaders.values():
        epoch_ids(loader)
    assert torch.equal(torch.get_rng_state(), torch_state)
    assert random.getstate() == python_state


def test_batch_contract_and_metadata_follow_shuffled_rows(datasets, vocab):
    original_ids = dict(vocab.token_to_id)
    original_counts = dict(vocab.frequencies)
    loaders = build_dataloaders(
        datasets["train"], datasets["val"], datasets["test"], DataLoaderConfig(batch_size=4)
    )
    for split, loader in loaders.items():
        reference = {sample["id"]: sample for sample in datasets[split]}
        for batch in loader:
            assert set(batch) == {
                "ids", "langs", "splits", "tokens", "tags",
                "input_ids", "label_ids", "lengths", "mask",
            }
            rows = [reference[i] for i in batch["ids"]]
            lengths = [row["length"] for row in rows]
            assert batch["lengths"].tolist() == lengths
            for field in ("input_ids", "label_ids", "lengths", "mask"):
                tensor = batch[field]
                assert tensor.device.type == "cpu"
                assert tensor.dtype == (torch.bool if field == "mask" else torch.long)
                assert tensor.shape == (
                    (len(rows),) if field == "lengths" else (len(rows), max(lengths))
                )
            mask = batch["mask"]
            assert torch.equal(mask.sum(1), batch["lengths"])
            assert torch.equal(batch["input_ids"] == PAD_ID, ~mask)
            assert torch.equal(batch["label_ids"] == LABEL_PAD_ID, ~mask)
            if split != "train":
                unknown = batch["input_ids"] == UNK_ID
                assert unknown.any() and mask[unknown].all()
            for i, row in enumerate(rows):
                assert batch["langs"][i] == row["lang"]
                assert batch["splits"][i] == row["split"] == split
                assert batch["tokens"][i] == row["tokens"]
                assert batch["tags"][i] == row["tags"]
                for field in ("input_ids", "label_ids"):
                    assert torch.equal(batch[field][i, mask[i]], row[field])
    assert vocab.token_to_id == original_ids
    assert vocab.frequencies == original_counts


def test_bilingual_batches_have_independent_maximum_lengths(synthetic_train_records, vocab):
    records = [{**synthetic_train_records[i], "split": "val"} for i in (0, 3, 2, 5)]
    loader = build_dataloader(NERDataset(records, vocab), "val", DataLoaderConfig(batch_size=2))
    first, second = loader
    assert first["langs"] == second["langs"] == ["fr", "en"]
    assert first["input_ids"].shape == (2, 7)
    assert second["input_ids"].shape == (2, 4)


def test_batch_mutation_does_not_affect_next_iteration_or_dataset(datasets):
    val = datasets["val"]
    loader = build_dataloader(val, "val")
    original = val[0]
    batch = next(iter(loader))
    batch["ids"].clear()
    batch["tokens"][0].clear()
    batch["tags"][0].clear()
    batch["input_ids"].zero_()
    batch["label_ids"].fill_(LABEL_PAD_ID)
    fresh = next(iter(loader))
    assert fresh["ids"][0] == val[0]["id"] == original["id"]
    for field in ("tokens", "tags"):
        assert fresh[field][0] == val[0][field] == original[field]
    for field in ("input_ids", "label_ids"):
        assert torch.equal(fresh[field][0], original[field])
        assert torch.equal(val[0][field], original[field])


def test_loader_preserves_provisional_annotations(
    vocab, initial_i_record, invalid_entity_transition_record
):
    dataset = NERDataset([initial_i_record, invalid_entity_transition_record], vocab)
    batch = next(iter(build_dataloader(dataset, "train")))
    observed = dict(zip(batch["ids"], batch["tags"], strict=True))
    assert observed[initial_i_record["id"]] == ["I-PER", "I-PER"]
    assert observed[invalid_entity_transition_record["id"]] == ["B-PER", "I-ORG"]


def test_one_worker_smoke(datasets):
    # Pytest runs the test in the parent. Workers import the module-level collator.
    dataset = datasets["train"]
    worker_loader = build_dataloader(
        dataset, "train", DataLoaderConfig(batch_size=4, num_workers=1)
    )
    serial_loader = build_dataloader(dataset, "train", DataLoaderConfig(batch_size=4))
    assert worker_loader.num_workers == 1
    assert worker_loader.collate_fn is collate_ner_batch
    batches = list(worker_loader)
    assert [len(batch["ids"]) for batch in batches] == [4, 2]
    for actual, expected in zip(batches, serial_loader, strict=True):
        for field in ("ids", "langs", "splits", "tokens", "tags"):
            assert actual[field] == expected[field]
        for field in ("input_ids", "label_ids", "lengths", "mask"):
            assert torch.equal(actual[field], expected[field])

"""Exercise the shared loader offline and use the real Moroccan evaluation files."""

import json
from collections import Counter

import pytest
from torch.utils.data import SequentialSampler

from discreta import donnees
from discreta.data.dataloaders import (
    DataLoaderConfig,
    build_dataloader,
    build_dataloaders,
    validate_vocabulary_compatibility,
)
from discreta.data.dataset import NERDataset
from discreta.data.labels import ID_TO_LABEL, LABEL_TO_ID, decode_labels
from discreta.data.partitions import load_partition_records
from discreta.data.vocabulary import UNK_ID, Vocabulary


def test_official_loader_owns_sampling_normalization_and_bio_repair(monkeypatch):
    # Replace only external inputs. Run the actual charger_partition for every split.
    def raw(lang, split):
        return [
            (["excluded"], ["O"]),
            (["L’équipe", "Atlas", "Rabat"], ["I-PER", "I-ORG", "I-LOC"]),
        ]

    monkeypatch.setattr(donnees, "charger_brut", raw)
    monkeypatch.setattr(donnees, "charger_indices", lambda: {"fr": [1], "en": [1]})
    train = load_partition_records("train")
    assert [(r["lang"], r["indice"]) for r in train] == [("fr", 1), ("en", 1)]
    assert train[0]["tokens"] == ["L'équipe", "Atlas", "Rabat"]
    assert train[0]["tags"] == ["B-PER", "B-ORG", "B-LOC"]
    vocab = Vocabulary.build(train)
    assert "excluded" not in vocab
    assert vocab.frequencies["L'équipe"] == 2
    assert NERDataset(train, vocab, strict_bio=True)[0]["label_ids"].tolist() == [1, 3, 5]
    ids = [r["id"] for r in train]
    for split in ("val", "test"):
        rows = load_partition_records(split)
        assert [r["indice"] for r in rows] == [0, 1, 0, 1]
        assert all(r["split"] == split for r in rows)
        dataset = NERDataset(rows, vocab, strict_bio=True)
        assert dataset[0]["input_ids"].tolist() == [UNK_ID]
        ids.extend(r["id"] for r in rows)
    assert len(set(ids)) == len(ids) == 10
    assert train == load_partition_records("train")


def test_adapter_does_not_apply_a_second_correction(monkeypatch):
    source = [
        {"langue": "fr", "indice": 0, "tokens": ["d’Atlas"], "tags": ["I-ORG"]},
        {"langue": "fr", "tokens": ["Rabat"], "tags": ["B-LOC"]},
    ]
    monkeypatch.setattr(donnees, "charger_partition", lambda split: source)
    rows = load_partition_records("val")
    assert rows[0]["tokens"] == ["d’Atlas"]
    assert rows[0]["tags"] == ["I-ORG"]
    assert "indice" not in rows[1]
    assert rows[0]["id"] != rows[1]["id"]
    assert "lang" not in source[0]
    source.reverse()
    assert load_partition_records("val")[1]["id"] == rows[0]["id"]


def test_duplicate_source_ids_are_rejected(monkeypatch):
    row = {"langue": "en", "indice": 0, "tokens": ["Hello"], "tags": ["O"]}
    monkeypatch.setattr(donnees, "charger_partition", lambda split: [row, row])
    with pytest.raises(ValueError, match="Duplicate"):
        load_partition_records("test")


@pytest.mark.parametrize("split", ["validation", "dev", None])
def test_invalid_partition_rejected_before_loading(split, monkeypatch):
    monkeypatch.setattr(donnees, "charger_partition", lambda _: pytest.fail("unexpected load"))
    with pytest.raises(ValueError, match="split"):
        load_partition_records(split)


def test_neural_ids_are_independent_of_shared_label_order():
    assert set(donnees.ETIQUETTES) == set(LABEL_TO_ID)
    assert len(LABEL_TO_ID) == 9
    assert [ID_TO_LABEL[i] for i in range(9)] == [
        "O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-MISC", "I-MISC"
    ]


@pytest.fixture
def maroc():
    return load_partition_records("maroc")


@pytest.fixture
def vocab(synthetic_train_records):
    return Vocabulary.build(synthetic_train_records)


@pytest.fixture
def datasets(vocab, synthetic_train_records, synthetic_val_records, synthetic_test_records):
    return tuple(
        NERDataset(records, vocab, strict_bio=True)
        for records in (synthetic_train_records, synthetic_val_records, synthetic_test_records)
    )


def test_all_moroccan_sentences_survive_strict_evaluation(maroc, datasets, vocab, tmp_path):
    assert len({r["id"] for r in maroc}) == len(maroc) == 70
    assert Counter(r["lang"] for r in maroc) == {"fr": 35, "en": 35}
    original = donnees.charger_partition("maroc")
    for row, source in zip(maroc, original, strict=True):
        assert row["lang"] == source["langue"]
        assert row["indice"] == source["indice"]
        assert row["tokens"] == source["tokens"] and row["tags"] == source["tags"]

    path = tmp_path / "vocab.json"
    vocab.save(path)
    restored = Vocabulary.load(path)
    evaluation = NERDataset(maroc, restored, strict_bio=True)
    assert evaluation.vocabulary_fingerprint == vocab.fingerprint
    assert restored.token_to_id == vocab.token_to_id
    assert "Salma" not in restored and evaluation[0]["input_ids"][0] == UNK_ID

    assert set(build_dataloaders(*datasets)) == {"train", "val", "test"}
    loaders = build_dataloaders(
        *datasets, DataLoaderConfig(batch_size=4, drop_last=True), maroc_dataset=evaluation
    )
    loader = loaders["maroc"]
    assert isinstance(loader.sampler, SequentialSampler)
    assert not loader.drop_last
    batches = list(loader)
    assert len(batches[-1]["ids"]) == 2
    assert [i for batch in batches for i in batch["ids"]] == [r["id"] for r in maroc]
    for batch in batches:
        assert set(batch["splits"]) == {"maroc"}
        for tags, ids, mask in zip(batch["tags"], batch["label_ids"], batch["mask"], strict=True):
            assert decode_labels(ids[mask].tolist()) == tags


def test_maroc_cannot_leak_into_vocabulary_or_selection(
    maroc, datasets, vocab, synthetic_train_records
):
    with pytest.raises(ValueError, match="split='train'"):
        Vocabulary.build([*synthetic_train_records, *maroc])
    evaluation = NERDataset(maroc, vocab)
    for role in ("train", "val", "test"):
        with pytest.raises(ValueError, match="maroc"):
            build_dataloader(evaluation, role)
    train, val, test = datasets
    with pytest.raises(ValueError, match="maroc"):
        validate_vocabulary_compatibility(train, evaluation)
    with pytest.raises(ValueError, match="maroc"):
        build_dataloaders(evaluation, val, test)
    with pytest.raises(ValueError, match="maroc"):
        build_dataloaders(train, evaluation, test)


def test_maroc_rejects_equal_size_foreign_mapping(maroc, datasets, vocab):
    other = Vocabulary({**vocab.frequencies, "John": 100})
    assert len(other) == len(vocab) and other.fingerprint != vocab.fingerprint
    with pytest.raises(ValueError, match="Incompatible vocabulary mapping for maroc"):
        build_dataloaders(*datasets, maroc_dataset=NERDataset(maroc, other))


def test_shared_evaluator_preserves_raw_predictions_for_crf_comparison(tmp_path):
    pytest.importorskip("seqeval", reason="Shared evaluator requires seqeval")
    from analyse.metriques import evaluer_fichier_jsonl, scores_par_langue

    # The original CRF scorer (ba1601c) passed predictions directly to strict IOB2.
    rows = [
        {"langue": "fr", "indice": 0, "tokens": ["Zoé"], "tags": ["B-PER"], "pred": ["I-PER"]},
        {"langue": "en", "indice": 0, "tokens": ["John"], "tags": ["B-PER"], "pred": ["B-PER"]},
    ]
    path = tmp_path / "synthetic_val_predictions.jsonl"
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf8")
    scores = evaluer_fichier_jsonl(path, reparer=False)
    assert scores == scores_par_langue(rows, [row["pred"] for row in rows], reparer=False)
    assert set(scores) == {"total", "fr", "en"}
    assert scores["total"]["micro"] == {"precision": 1.0, "recall": 0.5, "f1": 0.6667}
    assert scores["total"]["macro_f1"] == 0.6667
    assert scores["fr"]["par_type"]["PER"]["recall"] == 0.0
    assert scores["en"]["par_type"]["PER"]["recall"] == 1.0
    assert evaluer_fichier_jsonl(path, reparer=True)["total"]["micro"]["f1"] == 1.0

"""Offline training preparation and command-line wiring on temporary inputs."""

import hashlib
import json
from types import SimpleNamespace

import pytest

from discreta import donnees
from discreta.data.vocabulary import UNK_ID
from discreta.training import __main__ as cli
from discreta.training.prepare import (
    load_official_vocabulary, load_training_records, prepare_vocabulary,
)


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    """Use real shared parsing, sampling and normalization on tiny local files."""
    root = tmp_path / "corpus"
    indices = tmp_path / "indices.json"
    indices.write_text(json.dumps({"fr": [1], "en": [1]}), encoding="utf-8")
    monkeypatch.setattr(donnees, "DOSSIER_CORPUS", root)
    monkeypatch.setattr(donnees, "FICHIER_INDICES", indices)
    monkeypatch.setattr(donnees, "TAILLE_TRAIN", 1)
    monkeypatch.setattr(donnees, "urlretrieve", lambda *_: pytest.fail("unexpected download"))
    source = {"revision": "synthetic", "files": {}}
    for lang in ("fr", "en"):
        (root / lang).mkdir(parents=True)
        for split in ("train", "val", "test"):
            name = f"{lang}/{split}.conllu"
            tokens = [f"Excluded{lang}", f"L’équipe{lang}"] if split == "train" else [split + lang]
            (root / name).write_text(
                "".join(f"0\t{token}\tI-ORG\n\n" for token in tokens), encoding="utf-8"
            )
            source["files"][name] = {
                "sentences": len(tokens),
                "sha256": hashlib.sha256((root / name).read_bytes()).hexdigest(),
            }
    (root / "source.json").write_text(json.dumps(source), encoding="utf-8")
    return tmp_path / "vocabulary.json"


def test_preparation_retains_only_fixed_training_tokens(corpus):
    summary = prepare_vocabulary(corpus)
    assert summary["size"] == 4
    assert summary["train_overlaps"] == {"val": 0, "test": 0, "maroc": 0}
    assert summary["sentences"]["train"] == {"fr": 1, "en": 1}
    assert summary["sentences"]["maroc"] == {"fr": 35, "en": 35}
    assert prepare_vocabulary(corpus) == summary
    vocab = load_official_vocabulary(corpus)
    assert vocab.fingerprint == summary["fingerprint"]
    assert set(vocab.frequencies) == {"L'équipefr", "L'équipeen"}
    for held_out in ("Excludedfr", "valen", "testfr", "Salma"):
        assert vocab.get_id(held_out) == UNK_ID


def test_changed_source_stops_preparation(corpus):
    (donnees.DOSSIER_CORPUS / "en/train.conllu").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        prepare_vocabulary(corpus)
    assert not corpus.exists()


def test_preparation_rejects_near_duplicates_before_saving(corpus, monkeypatch):
    from discreta.training import prepare

    real_loader = prepare.load_partition_records

    def overlap(split):
        rows = real_loader(split)
        if split == "val":
            rows[0]["tokens"] = ["L'équipeFR123"]
        return rows

    monkeypatch.setattr(prepare, "load_partition_records", overlap)
    with pytest.raises(ValueError, match="leakage"):
        prepare_vocabulary(corpus)
    assert not corpus.exists()


def test_missing_corpus_never_triggers_download(tmp_path, monkeypatch):
    monkeypatch.setattr(donnees, "DOSSIER_CORPUS", tmp_path / "absent")
    with pytest.raises(FileNotFoundError, match="No download"):
        load_training_records()


def test_cli_only_passes_training_and_validation(corpus, tmp_path, monkeypatch):
    prepare_vocabulary(corpus)
    # Fitting must not require or read either official test file.
    monkeypatch.setattr(cli, "require_evaluator", lambda: None)
    monkeypatch.setattr(cli, "load_official_vocabulary", lambda: load_official_vocabulary(corpus))
    calls = []
    shared = donnees.charger_partition

    def track(split):
        calls.append(split)
        return shared(split)

    monkeypatch.setattr(donnees, "charger_partition", track)
    out = tmp_path / "experiment"

    def inspect_fit(architecture, vocab, train, val, *, config, output_dir):
        assert (train.split, val.split) == ("train", "val")
        assert architecture.vocab_size == len(vocab)
        assert (architecture.dropout, architecture.embedding_dim, architecture.hidden_dim) == (0.5, 8, 6)
        assert (config.batch_size, config.learning_rate, config.max_epochs) == (3, 0.02, 4)
        assert config.seed == 13 and config.patience is None and config.max_grad_norm == 1.0
        assert output_dir == out
        return SimpleNamespace(best_epoch=1, checkpoint=out / "best.pt")

    monkeypatch.setattr(cli, "fit", inspect_fit)
    cli.main([
        "--output-dir", str(out), "--dropout", "0.5", "--embedding-dim", "8",
        "--hidden-dim", "6", "--batch-size", "3", "--learning-rate", "0.02",
        "--epochs", "4", "--seed", "13", "--patience", "0", "--max-grad-norm", "1",
    ])
    assert calls == ["train", "val"]

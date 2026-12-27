"""Shared vocabulary tests using only synthetic data and temporary JSON files."""

import json

import pytest

from discreta.data.vocabulary import PAD_ID, PAD_TOKEN, UNK_ID, UNK_TOKEN, Vocabulary


@pytest.fixture
def vocab(synthetic_train_records):
    return Vocabulary.build(synthetic_train_records)


def test_special_tokens_and_embedding_row_order(vocab):
    assert vocab.pad_id == PAD_ID == 0
    assert vocab.unk_id == UNK_ID == 1
    assert vocab.get_token(0) == PAD_TOKEN == "<PAD>"
    assert vocab.get_token(1) == UNK_TOKEN == "<UNK>"
    assert vocab.encode(["<PAD>", "<UNK>"]) == [0, 1]
    assert len(vocab) == len(vocab.token_to_id) == len(vocab.id_to_token) == 28
    for index, token in enumerate(vocab.id_to_token):
        assert token in vocab
        assert vocab.get_id(token) == index
        assert vocab.get_token(index) == token


def test_shared_counts_and_ids_across_languages(vocab, synthetic_train_records):
    assert vocab.min_freq == 1
    assert sum(vocab.frequencies.values()) == 33
    assert len(vocab.frequencies) == 26
    assert vocab.frequencies["."] == 6
    assert vocab.frequencies["Rabat"] == vocab.frequencies["à"] == 2
    assert vocab.frequencies["Élodie"] == 1
    rabat_ids = {}
    for record in synthetic_train_records:
        tokens = record["tokens"]
        if "Rabat" in tokens:
            rabat_ids[record["lang"]] = vocab.encode(tokens)[tokens.index("Rabat")]
    assert rabat_ids == {"fr": 3, "en": 3}


def test_ids_follow_frequency_then_unicode_order(vocab, synthetic_train_records):
    reordered = Vocabulary.build(reversed(synthetic_train_records))
    assert reordered.token_to_id == vocab.token_to_id
    assert vocab.id_to_token == (
        "<PAD>", "<UNK>", ".", "Rabat", "à", "Atlas", "Banque", "Cup", "Il",
        "John", "Labs", "Martin", "New", "Nova", "Smith", "The", "World", "York",
        "at", "beautiful", "habite", "is", "ouvre", "pleut", "starts", "tomorrow",
        "works", "Élodie",
    )


def test_frequency_threshold_applies_after_combining_languages(synthetic_train_records):
    vocab = Vocabulary.build(synthetic_train_records, min_freq=2)
    assert vocab.id_to_token == ("<PAD>", "<UNK>", ".", "Rabat", "à")
    assert vocab.frequencies["John"] == 1
    assert "John" not in vocab
    assert vocab.encode(["John", "Rabat"]) == [UNK_ID, 3]
    assert len(Vocabulary.build(synthetic_train_records, min_freq=7)) == 2


@pytest.mark.parametrize("threshold", [0, -1, 1.0, True, False, None, "2"])
def test_invalid_min_freq(synthetic_train_records, threshold):
    with pytest.raises(ValueError, match="min_freq"):
        Vocabulary.build(synthetic_train_records, min_freq=threshold)


def test_exact_spelling_apostrophes_punctuation_and_repetition(synthetic_train_records):
    tokens = ["Élodie", "élodie", "Elodie", "E\u0301lodie", "l'", "l’", "!", "?", "!"]
    record = {**synthetic_train_records[0], "tokens": tokens, "tags": ["O"] * len(tokens)}
    vocab = Vocabulary.build([record])
    assert len(vocab) == len(set(tokens)) + 2
    assert vocab.frequencies["!"] == 2
    assert vocab.decode(vocab.encode(tokens)) == tokens


def test_encode_decode_and_unknown_tokens(vocab):
    tokens = ["Élodie", "Martin", "habite", "à", "Rabat", "."]
    ids = [27, 11, 20, 4, 3, 2]
    assert vocab.encode(tokens) == ids
    assert vocab.decode(ids) == tokens
    assert vocab.get_id("unknown") == UNK_ID
    assert vocab.decode(vocab.encode(["unknown", "Rabat"])) == ["<UNK>", "Rabat"]
    assert vocab.encode([]) == vocab.decode([]) == []


@pytest.mark.parametrize("index", [-100, -1, 28, 100, True, False, 2.0, "2", None])
def test_invalid_decoding_ids(vocab, index):
    with pytest.raises(ValueError, match="Invalid token ID"):
        vocab.decode([2, index])


@pytest.mark.parametrize("reserved", ["<PAD>", "<UNK>"])
def test_reserved_training_tokens_rejected_even_below_threshold(synthetic_train_records, reserved):
    synthetic_train_records[0]["tokens"][0] = reserved
    with pytest.raises(ValueError, match="Reserved token"):
        Vocabulary.build(synthetic_train_records, min_freq=2)


def test_rejects_non_training_and_missing_splits(
    synthetic_train_records, synthetic_val_records, synthetic_test_records
):
    missing_split = dict(synthetic_train_records[0])
    del missing_split["split"]
    for invalid in [*synthetic_val_records, *synthetic_test_records, missing_split]:
        with pytest.raises(ValueError, match="split='train'"):
            Vocabulary.build([*synthetic_train_records, invalid])


def test_rejects_invalid_training_inputs(
    empty_sentence_record, empty_token_record, unsupported_language_record
):
    for record in [empty_sentence_record, empty_token_record, unsupported_language_record]:
        with pytest.raises(ValueError, match="Record 0"):
            Vocabulary.build([record])


def test_held_out_encoding_cannot_update_training_state(
    vocab, synthetic_val_records, synthetic_test_records
):
    original_ids = dict(vocab.token_to_id)
    original_counts = dict(vocab.frequencies)
    size = len(vocab)
    for record in synthetic_val_records + synthetic_test_records:
        tokens = record["tokens"]
        ids = vocab.encode(tokens)
        assert UNK_ID in ids
        assert ids == [original_ids.get(token, UNK_ID) for token in tokens]
        assert len(vocab) == size
        assert vocab.token_to_id == original_ids
        assert vocab.frequencies == original_counts
    assert "Zoé" not in vocab and "Alice" not in vocab


def test_public_mappings_are_read_only(vocab):
    with pytest.raises(TypeError):
        vocab.token_to_id["Alice"] = 28
    with pytest.raises(TypeError):
        vocab.id_to_token[0] = "Alice"
    with pytest.raises(TypeError):
        vocab.frequencies["Alice"] = 1
    with pytest.raises(AttributeError):
        vocab.min_freq = 10
    with pytest.raises(AttributeError):
        vocab.pad_id = 3
    with pytest.raises(AttributeError):
        vocab.unk_id = 0


@pytest.mark.parametrize("threshold", [1, 2])
def test_utf8_json_round_trip(
    tmp_path, threshold, synthetic_train_records, synthetic_val_records, synthetic_test_records
):
    vocab = Vocabulary.build(synthetic_train_records, min_freq=threshold)
    path = tmp_path / "vocabulaire.json"
    vocab.save(path)
    raw = path.read_text(encoding="utf-8")
    assert "Élodie" in raw and "à" in raw
    assert json.loads(raw)["format_version"] == 1
    restored = Vocabulary.load(path)
    assert restored.min_freq == threshold
    assert restored.pad_id == 0 and restored.unk_id == 1
    assert restored.token_to_id == vocab.token_to_id
    assert restored.id_to_token == vocab.id_to_token
    assert restored.frequencies == vocab.frequencies
    for record in synthetic_train_records + synthetic_val_records + synthetic_test_records:
        ids = vocab.encode(record["tokens"])
        assert restored.encode(record["tokens"]) == ids
        assert restored.decode(ids) == vocab.decode(ids)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("format_version", 2),
        ("format_version", True),
        ("min_freq", 0),
        ("min_freq", 2),
        ("token_to_id", []),
        ("frequencies", None),
        ("frequencies", {"Rabat": 0}),
        ("frequencies", {"Rabat": True}),
        ("frequencies", {"<UNK>": 1}),
        ("frequencies", {"": 1}),
    ],
)
def test_rejects_inconsistent_metadata(tmp_path, vocab, field, value):
    path = tmp_path / "invalid.json"
    vocab.save(path)
    artifact = json.loads(path.read_text(encoding="utf-8"))
    artifact[field] = value
    path.write_text(json.dumps(artifact), encoding="utf-8")
    with pytest.raises(ValueError):
        Vocabulary.load(path)


@pytest.mark.parametrize(
    "updates",
    [
        {"<PAD>": 1, "<UNK>": 0},
        {"Rabat": 2},  # Duplicate of the period's ID.
        {"Rabat": -1},
        {"Rabat": 999},
        {"Rabat": 3.0},
        {"Rabat": "3"},
        {"<UNK>": True},
        {"Rabat": 4, "à": 3},  # Unique IDs, wrong alphabetical order.
        {"Alice": 28},
    ],
)
def test_rejects_corrupt_token_ids(tmp_path, vocab, updates):
    path = tmp_path / "invalid.json"
    vocab.save(path)
    artifact = json.loads(path.read_text(encoding="utf-8"))
    artifact["token_to_id"].update(updates)
    path.write_text(json.dumps(artifact), encoding="utf-8")
    with pytest.raises(ValueError):
        Vocabulary.load(path)


@pytest.mark.parametrize("token", ["<PAD>", "<UNK>", "Élodie"])
def test_rejects_missing_tokens(tmp_path, vocab, token):
    path = tmp_path / "invalid.json"
    vocab.save(path)
    artifact = json.loads(path.read_text(encoding="utf-8"))
    del artifact["token_to_id"][token]
    path.write_text(json.dumps(artifact), encoding="utf-8")
    with pytest.raises(ValueError):
        Vocabulary.load(path)


@pytest.mark.parametrize("raw", ["{", "[]", "{}"])
def test_rejects_malformed_or_incomplete_artifacts(tmp_path, raw):
    path = tmp_path / "invalid.json"
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError):
        Vocabulary.load(path)


def test_rejects_duplicate_json_keys_before_overwriting(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"min_freq": 1, "min_freq": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate vocabulary JSON key"):
        Vocabulary.load(path)

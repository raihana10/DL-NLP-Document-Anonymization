"""Invented bilingual records for unit tests only, independent of WikiNEuRal files."""

import pytest


def _record(lang, split, number, tokens, tags):
    return {
        "id": f"synthetic-{lang}-{split}-{number:03d}",
        "lang": lang,
        "split": split,
        "tokens": tokens,
        "tags": tags,
    }


@pytest.fixture
def synthetic_train_records():
    return [
        _record(
            "fr", "train", 1,
            ["Élodie", "Martin", "habite", "à", "Rabat", "."],
            ["B-PER", "I-PER", "O", "O", "B-LOC", "O"],
        ),
        _record(
            "fr", "train", 2,
            ["Banque", "Atlas", "ouvre", "à", "New", "York", "."],
            ["B-ORG", "I-ORG", "O", "O", "B-LOC", "I-LOC", "O"],
        ),
        _record("fr", "train", 3, ["Il", "pleut", "."], ["O", "O", "O"]),
        _record(
            "en", "train", 1,
            ["John", "Smith", "works", "at", "Nova", "Labs", "."],
            ["B-PER", "I-PER", "O", "O", "B-ORG", "I-ORG", "O"],
        ),
        _record(
            "en", "train", 2,
            ["The", "World", "Cup", "starts", "tomorrow", "."],
            ["O", "B-MISC", "I-MISC", "O", "O", "O"],
        ),
        _record(
            "en", "train", 3,
            ["Rabat", "is", "beautiful", "."],
            ["B-LOC", "O", "O", "O"],
        ),
    ]


@pytest.fixture
def synthetic_val_records():
    return [
        _record(
            "fr", "val", 1,
            ["Zoé", "visite", "Tétouan", "."],
            ["B-PER", "O", "B-LOC", "O"],
        ),
        _record(
            "en", "val", 1,
            ["John", "visits", "London", "."],
            ["B-PER", "O", "B-LOC", "O"],
        ),
    ]


@pytest.fixture
def synthetic_test_records():
    return [
        _record(
            "fr", "test", 1,
            ["Youssef", "travaille", "à", "Rabat", "."],
            ["B-PER", "O", "O", "B-LOC", "O"],
        ),
        _record(
            "en", "test", 1,
            ["Alice", "joins", "Nova", "Labs", "."],
            ["B-PER", "O", "B-ORG", "I-ORG", "O"],
        ),
    ]


def _invalid_record(case, **changes):
    """Give each negative test its own record with one deliberate defect."""
    return {
        "id": f"synthetic-invalid-{case}",
        "lang": "fr",
        "split": "train",
        "tokens": ["Aya", "Martin"],
        "tags": ["B-PER", "I-PER"],
        **changes,
    }


@pytest.fixture
def mismatched_lengths_record():
    return _invalid_record("lengths", tags=["B-PER"])


@pytest.fixture
def unknown_label_record():
    return _invalid_record("label", tags=["B-PER", "I-NAME"])


@pytest.fixture
def empty_sentence_record():
    return _invalid_record("empty-sentence", tokens=[], tags=[])


@pytest.fixture
def empty_token_record():
    return _invalid_record("empty-token", tokens=["Aya", ""])


@pytest.fixture
def initial_i_record():
    return _invalid_record("initial-i", tags=["I-PER", "I-PER"])


@pytest.fixture
def invalid_entity_transition_record():
    return _invalid_record("transition", tags=["B-PER", "I-ORG"])


@pytest.fixture
def unsupported_language_record():
    return _invalid_record("language", lang="es")


@pytest.fixture
def missing_tags_record():
    record = _invalid_record("missing-tags")
    del record["tags"]
    return record

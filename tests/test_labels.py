"""Check the WikiNEuRal mapping and the synthetic records used by data tests."""

from collections import Counter

import pytest

from discreta.data.labels import (
    ID_TO_LABEL,
    LABEL_PAD_ID,
    LABEL_TO_ID,
    NUM_CLASSES,
    decode_labels,
    encode_labels,
)


EXPECTED_LABELS = (
    "O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-MISC", "I-MISC",
)


def test_exact_wikineural_mapping():
    assert LABEL_TO_ID == {label: i for i, label in enumerate(EXPECTED_LABELS)}
    assert ID_TO_LABEL == dict(enumerate(EXPECTED_LABELS))
    assert NUM_CLASSES == 9
    assert sorted(LABEL_TO_ID.values()) == list(range(9))


def test_padding_is_separate_from_outside_label():
    assert LABEL_PAD_ID == -100
    assert LABEL_PAD_ID not in ID_TO_LABEL
    assert LABEL_PAD_ID not in LABEL_TO_ID.values()
    assert encode_labels(["O"]) == [0]
    assert decode_labels([0]) == ["O"]
    with pytest.raises(ValueError, match="-100"):
        decode_labels([0, LABEL_PAD_ID])


@pytest.mark.parametrize(
    ("labels", "ids"),
    [
        ([], []),
        (list(EXPECTED_LABELS), list(range(9))),
        (["B-PER", "I-PER", "O", "O", "B-LOC", "O"], [1, 2, 0, 0, 5, 0]),
        (["B-MISC", "I-MISC", "O", "B-ORG", "I-ORG"], [7, 8, 0, 3, 4]),
    ],
)
def test_complete_sequences_round_trip(labels, ids):
    assert encode_labels(labels) == ids
    assert decode_labels(ids) == labels
    assert decode_labels(encode_labels(labels)) == labels
    assert encode_labels(decode_labels(ids)) == ids


@pytest.mark.parametrize("bad_label", ["B-NAME", "I-UNKNOWN", "o", "", "<PAD>", None, 0])
def test_unknown_label_reports_position_and_value(bad_label):
    with pytest.raises(ValueError, match="Unknown BIO label at position 1") as error:
        encode_labels(["O", bad_label])
    assert repr(bad_label) in str(error.value)


@pytest.mark.parametrize("bad_id", [-1, 9, 100, "0", 1.0, False, True, None])
def test_invalid_id_reports_position_and_value(bad_id):
    with pytest.raises(ValueError, match="Invalid BIO class ID at position 1") as error:
        decode_labels([0, bad_id])
    assert repr(bad_id) in str(error.value)


def test_known_labels_preserve_invalid_transitions(
    initial_i_record, invalid_entity_transition_record
):
    assert encode_labels(initial_i_record["tags"]) == [2, 2]
    assert encode_labels(invalid_entity_transition_record["tags"]) == [1, 4]
    assert decode_labels([2, 2]) == ["I-PER", "I-PER"]
    assert decode_labels([1, 4]) == ["B-PER", "I-ORG"]


def test_synthetic_records_follow_split_contract(
    synthetic_train_records, synthetic_val_records, synthetic_test_records
):
    partitions = {
        "train": synthetic_train_records,
        "val": synthetic_val_records,
        "test": synthetic_test_records,
    }
    seen_ids = set()
    seen_sentences = set()
    for split, records in partitions.items():
        per_language = 3 if split == "train" else 1
        assert Counter(r["lang"] for r in records) == {"fr": per_language, "en": per_language}
        for record in records:
            assert set(record) == {"id", "lang", "split", "tokens", "tags"}
            assert record["split"] == split
            assert record["id"].startswith(f"synthetic-{record['lang']}-{split}-")
            assert record["id"] not in seen_ids
            seen_ids.add(record["id"])

            tokens, tags = record["tokens"], record["tags"]
            assert isinstance(tokens, list) and isinstance(tags, list)
            assert len(tokens) == len(tags) > 0
            assert all(isinstance(token, str) and token for token in tokens)
            assert tuple(tokens) not in seen_sentences
            seen_sentences.add(tuple(tokens))
            assert decode_labels(encode_labels(tags)) == tags


def test_training_records_cover_all_labels_and_multi_token_entities(synthetic_train_records):
    sequences = [r["tags"] for r in synthetic_train_records]
    assert {tag for tags in sequences for tag in tags} == set(EXPECTED_LABELS)
    pairs = {pair for tags in sequences for pair in zip(tags, tags[1:])}
    for kind in ("PER", "ORG", "LOC", "MISC"):
        assert (f"B-{kind}", f"I-{kind}") in pairs
    assert any(set(tags) == {"O"} for tags in sequences)
    assert len({len(tags) for tags in sequences}) > 1


def test_bilingual_tokens_keep_accents_punctuation_and_shared_words(synthetic_train_records):
    french = [r["tokens"] for r in synthetic_train_records if r["lang"] == "fr"]
    english = [r["tokens"] for r in synthetic_train_records if r["lang"] == "en"]
    assert ["Élodie", "Martin", "habite", "à", "Rabat", "."] in french
    assert any("Rabat" in sentence for sentence in english)


def test_each_held_out_record_contains_unseen_tokens(
    synthetic_train_records, synthetic_val_records, synthetic_test_records
):
    training_tokens = {token for r in synthetic_train_records for token in r["tokens"]}
    for record in synthetic_val_records + synthetic_test_records:
        assert set(record["tokens"]) - training_tokens


def test_negative_fixtures_keep_their_intended_defects(
    mismatched_lengths_record,
    unknown_label_record,
    empty_sentence_record,
    empty_token_record,
    unsupported_language_record,
    missing_tags_record,
):
    assert len(mismatched_lengths_record["tokens"]) != len(mismatched_lengths_record["tags"])
    with pytest.raises(ValueError, match="I-NAME"):
        encode_labels(unknown_label_record["tags"])
    assert empty_sentence_record["tokens"] == empty_sentence_record["tags"] == []
    assert "" in empty_token_record["tokens"]
    assert unsupported_language_record["lang"] == "es"
    assert "tags" not in missing_tags_record

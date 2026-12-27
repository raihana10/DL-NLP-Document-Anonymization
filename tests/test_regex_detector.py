"""Tests for email and phone detection and offsets in the original document."""

import pytest

from discreta.detection import regex_detector
from discreta.detection.regex_detector import (
    detect_emails,
    detect_phones,
    detect_regex_entities,
)


@pytest.mark.parametrize(
    "address",
    [
        "aya@example.com",
        "First.Last_42+News@Mail.Example.CO.UK",
        "user_19@sub-2.example.ma",
        "123@example.fr",
        "o'connor@example.org",
        "a@b.io",
    ],
)
def test_valid_email_preserves_spelling(address):
    assert detect_emails(address) == [
        {
            "type": "EMAIL",
            "text": address,
            "start": 0,
            "end": len(address),
            "source": "regex",
        }
    ]


@pytest.mark.parametrize(
    "invalid",
    [
        "@example.com",
        "aya@",
        "aya @example.com",
        "aya@ example.com",
        ".aya@example.com",
        "aya.@example.com",
        "aya..name@example.com",
        "bad..o'connor@example.com",
        "aya@@example.com",
        "aya@name@example.com",
        "aya@example.com@other.org",
        "aya@localhost",
        "aya@example.c",
        "aya@example.123",
        "aya@-mail.example.com",
        "aya@mail-.example.com",
        "aya@mail..example.com",
        "aya@exam_ple.com",
        "aya@example.com_bad",
        "aya@example.com-",
        "aya@example.com9",
        "aya@example.com..org",
        "aya@example.com.-org",
        "éaya@example.com",
        "aya@example.comé",
        "a" * 65 + "@example.org",
        "aya@" + "b" * 64 + ".org",
    ],
)
def test_invalid_email_does_not_yield_a_partial_match(invalid):
    assert detect_emails(f"Contact: {invalid} please.") == []


def test_address_length_limit_does_not_truncate_matches():
    address = "a" * 64 + "@" + ("b" * 63 + ".") * 2 + "c" * 58 + ".fr"
    assert len(address) == 254
    assert detect_emails(address)[0]["text"] == address
    assert detect_emails(address + "a") == []


@pytest.mark.parametrize(
    ("prefix", "suffix"),
    [
        ("Write to <", "> today."),
        ("For help, email ", "."),
        ("Écrivez à «", "», merci !"),
        ("Courriel (", "); téléphone indisponible."),
        ('Contact: "', '"!'),
        ("Send to '", "'..."),
        ("📧", "🙂"),
        ("Cafe\u0301 — ", "?"),
    ],
)
def test_surrounding_text_is_excluded(prefix, suffix):
    address = "Aya+pro@example.fr"
    text = prefix + address + suffix
    [match] = detect_emails(text)
    assert match["text"] == address
    assert match["start"] == len(prefix)
    assert match["end"] == len(prefix) + len(address)
    assert text[match["start"] : match["end"]] == address


def test_exact_character_offsets_after_accents_and_emoji():
    text = "Été 😊 : aya@example.com."
    assert detect_emails(text) == [
        {
            "type": "EMAIL",
            "text": "aya@example.com",
            "start": 8,
            "end": 23,
            "source": "regex",
        }
    ]


def test_multiple_and_repeated_emails_keep_document_order():
    text = "a@ex.fr, b@ex.org; a@ex.fr"
    matches = detect_emails(text)
    assert [(m["text"], m["start"], m["end"]) for m in matches] == [
        ("a@ex.fr", 0, 7),
        ("b@ex.org", 9, 17),
        ("a@ex.fr", 19, 26),
    ]


def test_malformed_address_does_not_hide_neighboring_addresses():
    text = "first@example.com,bad..name@example.org;last@example.fr"
    assert [m["text"] for m in detect_emails(text)] == [
        "first@example.com",
        "last@example.fr",
    ]


@pytest.mark.parametrize("text", ["", "   ", "Aucun courriel ici.", "No email here."])
def test_text_without_email(text):
    assert detect_emails(text) == []


@pytest.mark.parametrize(
    "number",
    [
        # Morocco, including local forms shared with France.
        "0612345678",
        "07-12-34-56-78",
        "05 22 12 34 56",
        "0522 123 456",
        "0612-345678",
        "+212 6 12 34 56 78",
        "00212 7 12 34 56 78",
        "00212522123456",
        "+212 522 123 456",
        "+212 (0) 612-345678",
        # France.
        "01.23.45.67.89",
        "(04) 12 34 56 78",
        "06 12 34 56 78",
        "07\u202f12\u202f34\u202f56\u202f78",
        "+33 1 23 45 67 89",
        "+33(0)6.12.34.56.78",
        "0033-7-12-34-56-78",
        "+33612345678",
        # North America and the UK.
        "+1 (202) 555-0123",
        "+1-202-555-0123",
        "+1.202.555.0123",
        "+12025550123",
        "+44 20 7946 0958",
        "+44 (0)20 7946 0958",
        "+44 (20) 7946 0958",
        "+44 7700 900123",
        "0044 121 496 0123",
    ],
)
def test_phone_preserves_format_and_contract(number):
    assert detect_phones(number) == [
        {
            "type": "PHONE",
            "text": number,
            "start": 0,
            "end": len(number),
            "source": "regex",
        }
    ]


def test_phone_offsets_after_accents_and_emoji():
    text = "Été 📞 : +212 6 12 34 56 78."
    [phone] = detect_phones(text)
    assert (phone["start"], phone["end"]) == (8, 26)
    assert text[phone["start"] : phone["end"]] == phone["text"] == "+212 6 12 34 56 78"


@pytest.mark.parametrize(
    ("prefix", "number", "suffix"),
    [
        ("Appelez le «", "06 12 34 56 78", "», merci !"),
        ("Call (", "+1 (202) 555-0123", ") today."),
        ("Tél. : ", "01.23.45.67.89", "."),
        ("📞", "05\u00a022\u00a012\u00a034\u00a056", "🙂"),
    ],
)
def test_phone_excludes_surrounding_punctuation(prefix, number, suffix):
    [phone] = detect_phones(prefix + number + suffix)
    assert phone["text"] == number
    assert phone["start"] == len(prefix)
    assert phone["end"] == len(prefix + number)


def test_multiple_and_repeated_phones_keep_distinct_offsets():
    text = "06 12 34 56 78; +1 (202) 555-0123, 06 12 34 56 78"
    assert [(p["text"], p["start"], p["end"]) for p in detect_phones(text)] == [
        ("06 12 34 56 78", 0, 14),
        ("+1 (202) 555-0123", 16, 33),
        ("06 12 34 56 78", 35, 49),
    ]


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Aucun numéro ici.",
        "2026",
        "01/09/2026",
        "2026-12-20",
        "06.12.2026",
        "Paris 75001, Rabat 10000",
        "ID 061234",
        "0.612345678",
        "123.0612345678",
        "0612345678.90",
        "0,0612345678",
        "0612345678,90",
        "ABC0612345678",
        "0612345678XYZ",
        "réf_0612345678",
        "ID-0612345678-AB",
        "0000000000",
        "061234567",
        "06123456789",
        "990612345678",
        "99 06 12 34 56 78",
        "06 12 34 56 78-90",
        "67(0612345678)",
        "06 12 34 56 78(90)",
        "06 12 34\n56 78",
        "+212 2 12 34 56 78",
        "+212 06 12 34 56 78",
        "+33 6 12 34 56",
        "+1 (202 555-0123",
        "+44 20 7946 09580",
    ],
)
def test_invalid_numbers_and_other_numeric_text(text):
    assert detect_phones(text) == []


@pytest.mark.parametrize(
    "address",
    [
        "0612345678@example.fr",
        "contact+0612345678@example.ma",
        "aya.06.12.34.56.78.work@example.org",
        "aya@sub.0612345678.example.com",
        "+33612345678.mail@example.fr",
    ],
)
def test_phone_like_email_parts_are_excluded(address):
    assert detect_emails(address)[0]["text"] == address
    assert detect_phones(address) == []


def test_phone_detection_skips_only_the_occurrences_inside_emails():
    text = "0612345678, a.0612345678.b@example.fr, x@0612345678.org, 0612345678"
    assert [p["start"] for p in detect_phones(text)] == [0, text.rindex("0612345678")]


@pytest.mark.parametrize("separator", [",", ", ", ";", " / ", "\n"])
def test_consecutive_phones_keep_their_offsets(separator):
    text = "0612345678" + separator + "0712345678"
    phones = detect_phones(text)
    assert [(p["text"], p["start"], p["end"]) for p in phones] == [
        ("0612345678", 0, 10),
        ("0712345678", 10 + len(separator), len(text)),
    ]
    assert detect_regex_entities(text) == phones


def test_comma_separated_list_accepts_formatted_numbers_and_repetitions():
    numbers = ["06 12 34 56 78", "00212 7 12 34 56 78", "06 12 34 56 78"]
    assert [p["text"] for p in detect_phones(",".join(numbers))] == numbers


@pytest.mark.parametrize(
    "text",
    ["0,0612345678", "0612345678,90", "1234567890,0712345678", "0612345678,07123456789"],
)
def test_decimal_comma_requires_complete_phone_candidates_on_both_sides(text):
    assert detect_phones(text) == []
    assert detect_regex_entities(text) == []


def test_decimal_commas_and_phone_separators_in_the_same_document():
    text = "0,0612345678 et 0612345678,90. Tél. 0612345678,0712345678"
    assert [p["start"] for p in detect_regex_entities(text)] == [
        text.rindex("0612345678"),
        text.rindex("0712345678"),
    ]


def test_unified_french_text_preserves_unicode_offsets_and_contract():
    text = "Été 📞 : 0612345678,0712345678 ou Aya+pro@example.fr."
    entities = detect_regex_entities(text)
    assert entities == [
        {"type": "PHONE", "text": "0612345678", "start": 8, "end": 18, "source": "regex"},
        {"type": "PHONE", "text": "0712345678", "start": 19, "end": 29, "source": "regex"},
        {"type": "EMAIL", "text": "Aya+pro@example.fr", "start": 33, "end": 51, "source": "regex"},
    ]
    for entity in entities:
        assert text[entity["start"] : entity["end"]] == entity["text"]


def test_unified_english_text_excludes_phone_inside_email():
    text = "Email a.0612345678.b@example.org or call +1 (202) 555-0123."
    assert [(e["type"], e["text"]) for e in detect_regex_entities(text)] == [
        ("EMAIL", "a.0612345678.b@example.org"),
        ("PHONE", "+1 (202) 555-0123"),
    ]


def test_unified_repeated_entities_are_ordered_by_position():
    text = "a@ex.fr, 0612345678; a@ex.fr, 0612345678"
    assert [(e["text"], e["start"], e["end"]) for e in detect_regex_entities(text)] == [
        ("a@ex.fr", 0, 7),
        ("0612345678", 9, 19),
        ("a@ex.fr", 21, 28),
        ("0612345678", 30, 40),
    ]


def test_unified_deduplicates_spans_and_prioritizes_email(monkeypatch):
    # Inject conflicts that the standalone phone detector normally removes.
    text = "0612345678a@ex.fr0712345678"

    def entity(kind, start, end):
        return dict(type=kind, text=text[start:end], start=start, end=end, source="regex")

    email = entity("EMAIL", 10, 17)
    left = entity("PHONE", 0, 10)
    right = entity("PHONE", 17, 27)
    phones = [
        left,
        left.copy(),
        entity("PHONE", 5, 15),
        entity("PHONE", 10, 17),
        entity("PHONE", 11, 14),
        entity("PHONE", 12, 22),
        right,
        right.copy(),
    ]
    monkeypatch.setattr(regex_detector, "detect_emails", lambda _: [email, email.copy()])
    monkeypatch.setattr(regex_detector, "detect_phones", lambda _: phones)
    assert detect_regex_entities(text) == [left, email, right]


@pytest.mark.parametrize("text", ["", "   ", "Aucune coordonnée ici.", "No contacts in 2026."])
def test_unified_without_entities(text):
    assert detect_regex_entities(text) == []

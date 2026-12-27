"""Locate email addresses and phone numbers in French and English text."""

import re


_EMAIL_PATTERN = re.compile(
    r"""
    (?<![\w.@%+!#$&=^~/-])          # Don't start inside a malformed address.
    (?<![\w.@%+'-]')                # Allow opening quotes, but don't split O'Connor.
    (?P<local>
        [A-Za-z0-9_%+-]+
        (?:[.'][A-Za-z0-9_%+-]+)*   # No leading, trailing or repeated dots.
    )
    @
    (?:                             # Each domain label starts and ends alphanumeric.
        [A-Za-z0-9]
        (?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?
        \.
    )+
    [A-Za-z]{2,63}                  # Alphabetic final domain label.
    (?![\w@%+-]|\.+[\w@%+-])        # Allow sentence punctuation, not a broken suffix.
    """,
    re.VERBOSE,
)


def detect_emails(text: str) -> list[dict[str, str | int]]:
    """Return common ASCII email addresses in document order.

    Positions are Python character indices into the unchanged input.
    The end index is exclusive, so text[start:end] returns the original address.
    """
    return [
        {
            "type": "EMAIL",
            "text": match.group(),
            "start": match.start(),
            "end": match.end(),
            "source": "regex",
        }
        for match in _EMAIL_PATTERN.finditer(text)
        if len(match["local"]) <= 64 and len(match.group()) <= 254
    ]


# Include French non-breaking spaces, but never join numbers across lines.
_SEP = r"[ .\u00a0\u202f-]"
_TRUNK = rf"(?:{_SEP}?\(0\))?{_SEP}?"
_PHONE_PATTERN = re.compile(
    rf"""
    # Check decimal commas separately once both neighboring spans are known.
    (?<![\w@+]) (?<!\w-) (?<!\d{_SEP}) (?<!\d\()
    (?:
        # Domestic FR/MA, or an international prefix with optional (0).
        (?:
            0[1-9] | \(0[1-9]\)
            | (?:\+|00) (?:212{_TRUNK}[567] | 33{_TRUNK}[1-9])
        )
        (?:
            (?:{_SEP}?[0-9]{{2}}){{4}}             # 06 12 34 56 78
            | {_SEP}?[0-9]{{2}} (?:{_SEP}?[0-9]{{3}}){{2}}  # 0522 123 456
        )
        |
        # North America, e.g. +1 (202) 555-0123.
        (?:\+|00)1{_SEP}?
        (?:\([2-9][0-9]{{2}}\) | [2-9][0-9]{{2}})
        {_SEP}?[2-9][0-9]{{2}} {_SEP}?[0-9]{{4}}
        |
        # UK, e.g. +44 20 7946 0958 or +44 7700 900123.
        (?:\+|00)44{_TRUNK}
        (?:
            (?:\([1-9][0-9]\) | [1-9][0-9]) (?:{_SEP}?[0-9]{{4}}){{2}}
            | [1-9][0-9]{{2}} {_SEP}?[0-9]{{3}} {_SEP}?[0-9]{{4}}
            | [1-9][0-9]{{3}} (?:{_SEP}?[0-9]{{3}}){{2}}
        )
    )
    (?![\w@+]|-\w|{_SEP}\d|\(\d)
    """,
    re.VERBOSE,
)


def _without_email_overlaps(phones, email_spans):
    """Filter ordered phones against ordered, half-open email spans in one pass."""
    emails = iter(email_spans)
    email = next(emails, None)
    for phone in phones:
        while email and email[1] <= phone["start"]:
            email = next(emails, None)
        if email is None or phone["end"] <= email[0]:
            yield phone


def detect_phones(text: str) -> list[dict[str, str | int]]:
    """Return phone-like spans in document order, excluding email addresses.

    The original formatting is preserved. Offsets are Python character indices
    with an exclusive end. A standalone ID formatted like a phone number can
    also match. A comma between digits separates two complete phone candidates
    but is otherwise treated as a decimal mark.
    These patterns do not verify country assignments or active lines.
    """
    candidates = (
        {
            "type": "PHONE",
            "text": match.group(),
            "start": match.start(),
            "end": match.end(),
            "source": "regex",
        }
        for match in _PHONE_PATTERN.finditer(text)
    )
    email_spans = (match.span() for match in _EMAIL_PATTERN.finditer(text))
    phones = list(_without_email_overlaps(candidates, email_spans))
    if not phones or "," not in text:
        return phones

    decimal_commas = {m.start() for m in re.finditer(r"(?<=\d),(?=\d)", text)}
    if not decimal_commas:
        return phones

    # A separator is exactly at one phone's end and just before the next start.
    ends = {p["end"] for p in phones}
    before_starts = {p["start"] - 1 for p in phones}
    decimal_commas -= ends & before_starts
    return [
        p
        for p in phones
        if p["end"] not in decimal_commas and p["start"] - 1 not in decimal_commas
    ]


def detect_regex_entities(text: str) -> list[dict[str, str | int]]:
    """Return unique email and phone spans in document order.

    Emails take precedence over any overlapping phone. Identical text at
    different positions represents separate occurrences.
    """
    emails = detect_emails(text)
    phones = detect_phones(text)
    email_spans = ((e["start"], e["end"]) for e in emails)
    entities = {(e["start"], e["end"]): e for e in emails}
    for phone in _without_email_overlaps(phones, email_spans):
        entities[phone["start"], phone["end"]] = phone
    return [entities[span] for span in sorted(entities)]

"""Integration with the API's French span names and the shared masking rules."""

import json
from collections import Counter

from discreta.donnees import RACINE
from discreta.masquage import masquer_texte, resoudre_chevauchements
from discreta.regles import detecter_regles


def test_unicode_spans_and_masking_priority():
    text = "😀 Été : aya@example.ma, +212 6 12 34 56 78."
    rules = detecter_regles(text)
    assert rules == [
        {"type": "EMAIL", "debut": 8, "fin": 22, "texte": "aya@example.ma", "source": "regle"},
        {"type": "TELEPHONE", "debut": 24, "fin": 42,
         "texte": "+212 6 12 34 56 78", "source": "regle"},
    ]
    for entity in rules:
        assert text[entity["debut"]:entity["fin"]] == entity["texte"]
    model = {"type": "PER", "debut": 8, "fin": 11, "texte": "aya", "source": "modele"}
    assert resoudre_chevauchements([model, *rules]) == rules
    assert masquer_texte(text, [model, *rules]) == "😀 Été : [EMAIL], [TELEPHONE]."


def test_order_repetitions_and_email_priority():
    text = "0612345678;0612345678@example.ma, 0612345678"
    rules = detecter_regles(text)
    assert [e["type"] for e in rules] == ["TELEPHONE", "EMAIL", "TELEPHONE"]
    assert [e["debut"] for e in rules] == [0, 11, text.rindex("0612345678")]
    assert detecter_regles("") == []


def test_all_moroccan_email_and_phone_annotations():
    path = RACINE / "data" / "complementaire" / "maroc_positions.jsonl"
    rows = path.read_text(encoding="utf-8").splitlines()
    assert len(rows) == 70
    counts = Counter()
    for line in rows:
        row = json.loads(line)
        expected = [
            {**span, "source": "regle"} for span in row["pii"]
            if span["type"] in {"EMAIL", "TELEPHONE"}
        ]
        assert detecter_regles(row["texte"]) == expected, row["id"]
        counts.update(span["type"] for span in expected)
    assert counts == {"EMAIL": 4, "TELEPHONE": 6}

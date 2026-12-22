"""Tests de l'étape 3 : jeu complémentaire marocain."""
import json

from discreta.donnees import ETIQUETTES, RACINE, charger_partition, reparer_bio


def test_etiquettes_valides():
    for e in charger_partition("maroc"):
        assert len(e["tokens"]) == len(e["tags"])
        assert set(e["tags"]) <= set(ETIQUETTES)
        assert reparer_bio(e["tags"]) == e["tags"]


def test_jeu_maroc_positions():
    lignes = (RACINE / "data" / "complementaire" / "maroc_positions.jsonl").read_text(encoding="utf8").splitlines()
    phrases = [json.loads(l) for l in lignes]
    assert {p["langue"] for p in phrases} == {"fr", "en"}
    assert any(not p["entites"] for p in phrases), "le jeu doit contenir des phrases sans entité"
    for p in phrases:
        for e in p["entites"] + p["pii"]:
            assert p["texte"][e["debut"]:e["fin"]] == e["texte"]

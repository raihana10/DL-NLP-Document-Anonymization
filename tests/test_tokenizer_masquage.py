"""Tests unitaires du tokenizer avec positions et du masquage par positions."""
import pytest

from discreta.masquage import (
    CATEGORIES_MASQUEES_PAR_DEFAUT,
    masquer_texte,
    resoudre_chevauchements,
)
from discreta.tokenizer import extraire_entites_bio, tokeniser_avec_positions


# --- Tokenizer avec positions ------------------------------------------------
def test_tokeniser_phrase_simple():
    texte = "Salma Idrissi travaille chez Atlas Conseil à Tétouan."
    toks = tokeniser_avec_positions(texte)
    assert [t.texte for t in toks] == [
        "Salma", "Idrissi", "travaille", "chez", "Atlas", "Conseil", "à", "Tétouan", "."
    ]
    for t in toks:
        assert texte[t.debut:t.fin] == t.texte


@pytest.mark.parametrize("texte", [
    "L’équipe d’Atlas Conseil est à Tétouan.",
    "😀 Salma Idrissi travaille à Tétouan 🎉.",
    "Contact : سلمى إدريسي, Salma Idrissi, Tétouan.",
    "Salma\tIdrissi\n\nhabite   à\r\nTétouan.",
    "Prix : 1 500 € — remise de 20 % (voir § 3).",
])
def test_positions_exactes_cas_limites(texte):
    toks = tokeniser_avec_positions(texte)
    assert len(toks) > 0
    for t in toks:
        assert 0 <= t.debut < t.fin <= len(texte)
        # Normalisation apostrophe courbe -> droite, longueur inchangée
        assert len(t.texte) == t.fin - t.debut
        assert t.texte == texte[t.debut:t.fin].replace("\u2019", "'")


def test_tokeniser_vide_ou_espaces():
    assert tokeniser_avec_positions("") == []
    assert tokeniser_avec_positions("   \n\t  ") == []


def test_extraire_entites_bio_multi_tokens_et_espaces():
    texte = "Salma\tIdrissi travaille chez Atlas Conseil à Tétouan."
    toks = tokeniser_avec_positions(texte)
    tags = ["B-PER", "I-PER", "O", "O", "B-ORG", "I-ORG", "O", "B-LOC", "O"]
    entites = extraire_entites_bio(texte, toks, tags)
    assert entites == [
        {"debut": 0, "fin": 13, "type": "PER", "texte": "Salma\tIdrissi", "source": "modele"},
        {"debut": 29, "fin": 42, "type": "ORG", "texte": "Atlas Conseil", "source": "modele"},
        {"debut": 45, "fin": 52, "type": "LOC", "texte": "Tétouan", "source": "modele"},
    ]
    for e in entites:
        assert texte[e["debut"]:e["fin"]] == e["texte"]


def test_extraire_entites_bio_repare_i_isole():
    texte = "😀 Salma travaille à Fès."
    toks = tokeniser_avec_positions(texte)
    # 😀=O, Salma=I-PER (isolé -> B-PER), travaille=O, à=O, Fès=I-LOC (isolé -> B-LOC), .=O
    tags = ["O", "I-PER", "O", "O", "I-LOC", "O"]
    entites = extraire_entites_bio(texte, toks, tags)
    assert [(e["type"], e["texte"]) for e in entites] == [("PER", "Salma"), ("LOC", "Fès")]
    for e in entites:
        assert texte[e["debut"]:e["fin"]] == e["texte"]


def test_extraire_entites_longueur_invalide():
    toks = tokeniser_avec_positions("Bonjour Salma")
    with pytest.raises(ValueError):
        extraire_entites_bio("Bonjour Salma", toks, ["O"])


# --- Masquage par positions --------------------------------------------------
def test_masquer_texte_par_defaut_ignore_misc():
    texte = "Salma Idrissi parle français chez Atlas Conseil à Tétouan."
    entites = [
        {"debut": 0, "fin": 13, "type": "PER", "texte": "Salma Idrissi", "source": "modele"},
        {"debut": 20, "fin": 28, "type": "MISC", "texte": "français", "source": "modele"},
        {"debut": 34, "fin": 47, "type": "ORG", "texte": "Atlas Conseil", "source": "modele"},
        {"debut": 50, "fin": 57, "type": "LOC", "texte": "Tétouan", "source": "modele"},
    ]
    assert "MISC" not in CATEGORIES_MASQUEES_PAR_DEFAUT
    masque = masquer_texte(texte, entites)
    assert masque == "[PER] parle français chez [ORG] à [LOC]."


def test_masquer_texte_categories_et_remplacement_personnalise():
    texte = "Contact : salma@exemple.ma, Salma (Maroc)."
    entites = [
        {"debut": 10, "fin": 26, "type": "EMAIL", "texte": "salma@exemple.ma", "source": "regle"},
        {"debut": 28, "fin": 33, "type": "PER", "texte": "Salma", "source": "modele"},
        {"debut": 35, "fin": 40, "type": "LOC", "texte": "Maroc", "source": "modele"},
    ]
    assert masquer_texte(texte, entites, categories={"EMAIL"}, remplacement="***") == (
        "Contact : ***, Salma (Maroc)."
    )
    assert masquer_texte(texte, entites, categories=set()) == texte


def test_masquer_texte_emojis_et_accents_sans_decalage():
    texte = "😀 Salma Idrissi — L’équipe à Fès 🎉"
    entites = [
        {"debut": 2, "fin": 15, "type": "PER", "texte": "Salma Idrissi", "source": "modele"},
        {"debut": 29, "fin": 32, "type": "LOC", "texte": "Fès", "source": "modele"},
    ]
    assert masquer_texte(texte, entites) == "😀 [PER] — L’équipe à [LOC] 🎉"


def test_resoudre_chevauchements_priorise_regle_et_plus_long():
    entites = [
        {"debut": 0, "fin": 10, "type": "PER", "texte": "salma@ex.m", "source": "modele"},
        {"debut": 0, "fin": 12, "type": "EMAIL", "texte": "salma@ex.ma", "source": "regle"},
        {"debut": 20, "fin": 25, "type": "LOC", "texte": "Atlas", "source": "modele"},
        {"debut": 20, "fin": 33, "type": "ORG", "texte": "Atlas Conseil", "source": "modele"},
    ]
    resolues = resoudre_chevauchements(entites)
    assert [(e["type"], e["debut"], e["fin"]) for e in resolues] == [
        ("EMAIL", 0, 12),
        ("ORG", 20, 33),
    ]


def test_masquer_texte_bornes_invalides():
    with pytest.raises(ValueError):
        masquer_texte("Salma", [{"debut": 0, "fin": 99, "type": "PER"}])

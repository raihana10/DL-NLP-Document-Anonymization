"""Tests de l'étape 1 : corrections du corpus et partitions fixes."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from discreta.donnees import (ETIQUETTES, FICHIER_INDICES, RACINE, TAILLE_TRAIN, charger_partition,
                              forme_simple, normaliser_token, reparer_bio)


# --- Corrections -------------------------------------------------------------
@pytest.mark.parametrize("avant, apres", [
    (["O", "I-PER", "I-PER"], ["O", "B-PER", "I-PER"]),          # I en début d'entité
    (["I-LOC"], ["B-LOC"]),                                       # I en début de phrase
    (["B-ORG", "I-PER"], ["B-ORG", "B-PER"]),                     # I d'un autre type
    (["B-PER", "I-PER", "O", "B-LOC"], ["B-PER", "I-PER", "O", "B-LOC"]),  # déjà valide : inchangé
])
def test_reparer_bio(avant, apres):
    assert reparer_bio(avant) == apres


def test_normalisation_garde_la_longueur():
    for mot in ["l’abbaye", "aujourd’hui", "O’Neil", "sans"]:
        assert len(normaliser_token(mot)) == len(mot)
        assert "\u2019" not in normaliser_token(mot)


def test_neuf_etiquettes():
    assert len(ETIQUETTES) == 9


# --- Partitions ----------------------------------------------------------------
corpus = pytest.mark.skipif(not (RACINE / "wikineural" / "fr" / "train.conllu").exists(),
                            reason="corpus WikiNEuRal non téléchargé")


def test_fichier_indices():
    indices = json.loads(FICHIER_INDICES.read_text(encoding="utf8"))
    assert indices["graine"] == 42
    for langue in ("fr", "en"):
        assert len(indices[langue]) == len(set(indices[langue])) == TAILLE_TRAIN
        assert indices[langue] == sorted(indices[langue])


@corpus
def test_aucune_fuite_vers_val_test():
    formes_eval = {forme_simple(e["tokens"]) for p in ("val", "test")
                   for e in charger_partition(p, normaliser=False)}
    train = charger_partition("train", normaliser=False)
    assert len(train) == 2 * TAILLE_TRAIN
    assert not any(forme_simple(e["tokens"]) in formes_eval for e in train)


@corpus
def test_etiquettes_valides_apres_reparation():
    for p in ("train", "val", "test"):
        for e in charger_partition(p):
            assert len(e["tokens"]) == len(e["tags"])
            assert set(e["tags"]) <= set(ETIQUETTES)
            assert reparer_bio(e["tags"]) == e["tags"]

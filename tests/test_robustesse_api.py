"""Tests de robustesse de l'API (voir docs/contrat_api.md).

Ils vérifient ce que l'utilisateur peut casser : texte vide, texte trop long, fichier illisible,
accents et caractères inattendus, positions décalées, journalisation du texte.
Tant que app.py n'existe pas, ils sont ignorés (skipped).

Lancement : python -m pytest tests -v
"""
import logging

import pytest

app_module = pytest.importorskip("app", reason="app.py (API FastAPI) pas encore disponible")
from fastapi.testclient import TestClient

client = TestClient(app_module.app)
LONGUEUR_MAX = getattr(app_module, "LONGUEUR_MAX", 20_000)
ROUTE = "/api/detecter"
ROUTE_FICHIER = "/api/detecter-fichier"


def detecter(texte):
    return client.post(ROUTE, json={"texte": texte})


def verifier_positions(texte, entites):
    """Chaque entité doit désigner exactement son texte dans l'original, sans chevauchement."""
    for e in entites:
        assert 0 <= e["debut"] < e["fin"] <= len(texte), e
        assert texte[e["debut"]:e["fin"]] == e["texte"], e
    triees = sorted(entites, key=lambda e: e["debut"])
    for a, b in zip(triees, triees[1:]):
        assert a["fin"] <= b["debut"], f"chevauchement : {a} / {b}"


def a_un_message(reponse):
    detail = reponse.json().get("detail")
    return bool(detail) and (isinstance(detail, str) or isinstance(detail, list))


# --- Fonctionnement normal -------------------------------------------------
def test_sante():
    assert client.get("/health").status_code == 200


def test_phrase_de_la_fiche():
    texte = "Salma Idrissi travaille chez Atlas Conseil à Tétouan."
    r = detecter(texte)
    assert r.status_code == 200
    verifier_positions(texte, r.json()["entites"])


def test_phrase_sans_entite_ne_plante_pas():
    texte = "Le rapport doit être envoyé avant la fin de la semaine."
    r = detecter(texte)
    assert r.status_code == 200
    assert isinstance(r.json()["entites"], list)


# --- Entrées invalides : message clair --------------------------------------
@pytest.mark.parametrize("texte", ["", "   ", "\n\t\n"])
def test_texte_vide_refuse(texte):
    r = detecter(texte)
    assert r.status_code in (400, 422)
    assert a_un_message(r)


def test_champ_absent():
    r = client.post(ROUTE, json={"contenu": "bonjour"})
    assert r.status_code == 422


def test_json_invalide():
    r = client.post(ROUTE, content=b"{pas du json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422


def test_texte_trop_long_refuse_sans_troncature():
    r = detecter("a " * (LONGUEUR_MAX // 2 + 10))
    assert r.status_code == 413, "un texte trop long doit être refusé, pas tronqué en silence"
    assert a_un_message(r)


def test_texte_a_la_limite_accepte():
    texte = ("Salma Idrissi habite à Tétouan. " * (LONGUEUR_MAX // 32 + 1))[:LONGUEUR_MAX]
    r = detecter(texte)
    assert r.status_code == 200
    verifier_positions(texte, r.json()["entites"])


# --- Caractères inattendus : conservés, positions justes --------------------
@pytest.mark.parametrize("texte", [
    "Hélène Ouaçi a visité Laâyoune et Fès.",                 # accents
    "L’équipe d’Atlas Conseil est à Tétouan.",                 # apostrophes courbes
    "😀 Salma Idrissi travaille à Tétouan 🎉.",                # émojis (positions décalées en JS)
    "Contact : سلمى إدريسي, Salma Idrissi, Tétouan.",          # écriture arabe
    "Salma\tIdrissi\n\nhabite   à\r\nTétouan.",                # tabulations, retours à la ligne, espaces multiples
    "SALMA IDRISSI TRAVAILLE CHEZ ATLAS CONSEIL.",              # tout en majuscules
    "salma idrissi travaille chez atlas conseil.",              # tout en minuscules
    "Prix : 1 500 € — remise de 20 % (voir § 3).",             # symboles
    "\u200bSalma\u00a0Idrissi\u200b à Tétouan.",               # espace insécable, caractère invisible
])
def test_caracteres_inattendus(texte):
    r = detecter(texte)
    assert r.status_code == 200
    verifier_positions(texte, r.json()["entites"])


# --- Règles complémentaires --------------------------------------------------
@pytest.mark.parametrize("texte, attendu, type_", [
    ("Écrivez à khadija.alaoui@exemple.ma demain.", "khadija.alaoui@exemple.ma", "EMAIL"),
    ("Appelez le +212 6 12 34 56 78 ce soir.", "+212 6 12 34 56 78", "TELEPHONE"),
    ("Mon numéro : 0661234567.", "0661234567", "TELEPHONE"),
])
def test_regles_email_telephone(texte, attendu, type_):
    r = detecter(texte)
    assert r.status_code == 200
    entites = r.json()["entites"]
    verifier_positions(texte, entites)
    assert any(e["texte"] == attendu and e["type"] == type_ for e in entites), entites


# --- Fichiers ----------------------------------------------------------------
def test_fichier_utf8_accepte():
    contenu = "Salma Idrissi travaille à Tétouan.".encode("utf8")
    r = client.post(ROUTE_FICHIER, files={"fichier": ("note.txt", contenu, "text/plain")})
    assert r.status_code == 200


def test_fichier_latin1_refuse():
    contenu = "Hélène habite à Fès.".encode("latin-1")
    r = client.post(ROUTE_FICHIER, files={"fichier": ("note.txt", contenu, "text/plain")})
    assert r.status_code == 400
    assert a_un_message(r)


def test_fichier_binaire_refuse():
    contenu = bytes(range(256)) * 4
    r = client.post(ROUTE_FICHIER, files={"fichier": ("image.txt", contenu, "text/plain")})
    assert r.status_code == 400
    assert a_un_message(r)


def test_fichier_vide_refuse():
    r = client.post(ROUTE_FICHIER, files={"fichier": ("vide.txt", b"", "text/plain")})
    assert r.status_code in (400, 422)


# --- Confidentialité -----------------------------------------------------------
def test_texte_non_journalise(caplog, capsys):
    secret = "Zineb Secretcanari habite au 12 rue des Orangers à Tétouan."
    with caplog.at_level(logging.DEBUG):
        detecter(secret)
    sortie = capsys.readouterr()
    for trace in (caplog.text, sortie.out, sortie.err):
        assert "Secretcanari" not in trace, "le texte soumis ne doit pas apparaître dans les journaux"

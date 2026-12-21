"""Chargement de WikiNEuRal (français + anglais) et partitions fixes du projet.

Toute l'équipe passe par ce module : ainsi, le CRF, le BiLSTM et l'évaluation
voient exactement les mêmes phrases, avec les mêmes corrections.
"""
import json
import random
import re
from pathlib import Path
from urllib.request import urlretrieve

RACINE = Path(__file__).resolve().parent.parent
DOSSIER_CORPUS = RACINE / "wikineural"
FICHIER_INDICES = RACINE / "data" / "indices_train.json"
URL = "https://raw.githubusercontent.com/Babelscape/wikineural/master/data/wikineural"

LANGUES = ("fr", "en")
PARTITIONS = ("train", "val", "test")
TYPES = ("PER", "LOC", "ORG", "MISC")
ETIQUETTES = ("O",) + tuple(f"{p}-{t}" for t in TYPES for p in "BI")  # 9 étiquettes

GRAINE = 42
TAILLE_TRAIN = 50_000  # phrases d'entraînement par langue


# --------------------------------------------------------------------------
# Lecture brute
# --------------------------------------------------------------------------
# lit un fichier « position <tab> mot <tab> étiquette » ; une ligne vide sépare les phrases
def lire_conllu(chemin):
    """Lit un fichier « position <tab> mot <tab> étiquette » ; une ligne vide sépare les phrases."""
    phrases, tokens, tags = [], [], []
    for ligne in Path(chemin).read_text(encoding="utf8").split("\n"):
        if ligne.strip():
            _, mot, tag = ligne.split("\t")
            tokens.append(mot)
            tags.append(tag)
        elif tokens:
            phrases.append((tokens, tags))
            tokens, tags = [], []
    if tokens:
        phrases.append((tokens, tags))
    return phrases

# charger le fichier conllu d'une langue et d'une partition, le télécharger au besoin
def charger_brut(langue, partition):
    """Phrases d'une langue et d'une partition, téléchargées au premier appel."""
    chemin = DOSSIER_CORPUS / langue / f"{partition}.conllu"
    if not chemin.exists():
        chemin.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(f"{URL}/{langue}/{partition}.conllu", chemin)
    return lire_conllu(chemin)


# --------------------------------------------------------------------------
# Corrections décidées après l'analyse exploratoire
# --------------------------------------------------------------------------
# remplace l'apostrophe courbe par l'apostrophe droite, pour éviter des doublons de tokens
def normaliser_token(mot):
    """Apostrophe courbe -> droite. Un caractère remplace un caractère : les positions ne bougent pas."""
    return mot.replace("\u2019", "'")

# transforme chaque I-X isolé (qui ne suit ni B-X ni I-X) en B-X, pour obtenir un IOB2 valide
def reparer_bio(tags):
    """Transforme chaque I-X isolé (qui ne suit ni B-X ni I-X) en B-X, pour obtenir un IOB2 valide."""
    repares = list(tags)
    for i, t in enumerate(repares):
        if t.startswith("I-") and (i == 0 or repares[i - 1][2:] != t[2:]):
            repares[i] = "B-" + t[2:]
    return repares


# --------------------------------------------------------------------------
# Partitions fixes
# --------------------------------------------------------------------------
# met en forme simple une phrase : sans casse, ponctuation ni chiffres ; deux phrases de même forme sont des quasi-doublons
def forme_simple(tokens):
    """Phrase sans casse, ponctuation ni chiffres : deux phrases de même forme sont des quasi-doublons."""
    return re.sub(r"[\W\d_]+", " ", " ".join(tokens).lower()).strip()

# retire les quasi-doublons de val/test et tire `taille` phrases d'entraînement par langue, graine fixe pour reproductibilité
def creer_indices(graine=GRAINE, taille=TAILLE_TRAIN):
    """Tire `taille` phrases d'entraînement par langue, après retrait des quasi-doublons de val/test.

    Reproduit exactement le tirage du notebook 01_analyse_exploratoire.
    """
    formes_eval = {forme_simple(t) for l in LANGUES for p in ("val", "test") for t, _ in charger_brut(l, p)}
    indices, retires = {}, {}
    for langue in LANGUES:
        train = charger_brut(langue, "train")
        candidats = [i for i, (t, _) in enumerate(train) if forme_simple(t) not in formes_eval]
        retires[langue] = len(train) - len(candidats)
        indices[langue] = sorted(random.Random(graine).sample(candidats, taille))
    return {"graine": graine, "quasi_doublons_retires": retires, **indices}


def charger_indices():
    return json.loads(FICHIER_INDICES.read_text(encoding="utf8"))

# point d'entrée unique pour charger les phrases d'une partition, avec normalisation et réparation des étiquettes
def charger_partition(partition, langues=LANGUES, normaliser=True, reparer=True):
    """Liste de dictionnaires {langue, indice, tokens, tags} prêts pour l'entraînement ou l'évaluation.

    - train : seulement les 50 000 phrases par langue de data/indices_train.json ;
    - val, test : partitions complètes des auteurs ;
    - maroc : jeu complémentaire fictif (test de généralisation uniquement, jamais d'entraînement).
    """
    if partition not in PARTITIONS + ("maroc",):
        raise ValueError(f"partition inconnue : {partition}")
    garder = charger_indices() if partition == "train" else None
    exemples = []
    for langue in langues:
        if partition == "maroc":
            phrases = lire_conllu(RACINE / "data" / "complementaire" / f"maroc_{langue}.conllu")
        else:
            phrases = charger_brut(langue, partition)
        positions = garder[langue] if garder else range(len(phrases))
        for i in positions:
            tokens, tags = phrases[i]
            exemples.append({
                "langue": langue,
                "indice": i,
                "tokens": [normaliser_token(m) for m in tokens] if normaliser else list(tokens),
                "tags": reparer_bio(tags) if reparer else list(tags),
            })
    return exemples

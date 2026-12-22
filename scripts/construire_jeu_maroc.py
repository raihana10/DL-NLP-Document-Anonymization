"""Convertit le jeu complémentaire marocain (fichier lisible) en données d'évaluation.

Entrée  : data/complementaire/maroc_source.jsonl
          une phrase par ligne : texte brut + entités [texte, type] dans leur ordre d'apparition
          + informations à format connu (pii) [texte, type] pour évaluer les expressions régulières.
Sorties : data/complementaire/maroc_fr.conllu, maroc_en.conllu   même format que WikiNEuRal (BIO)
          data/complementaire/maroc_positions.jsonl              positions en caractères (masquage, regex)

Usage : python scripts/construire_jeu_maroc.py
"""
import json
import re
from collections import Counter
from pathlib import Path

DOSSIER = Path(__file__).resolve().parent.parent / "data" / "complementaire"

# Découpage proche de WikiNEuRal : élisions françaises (l', d', qu'...) gardées avec leur apostrophe,
# « 's » anglais séparé, mots avec traits d'union internes, puis tout autre signe isolé.
MOTIF = re.compile(r"(?i:\b(?:jusqu|lorsqu|puisqu|qu|[cdjlmnst])['’](?=\w))|['’]s\b|\w+(?:-\w+)*|[^\w\s]")


def tokeniser(texte):
    return [(m.group(), m.start(), m.end()) for m in MOTIF.finditer(texte)]


def localiser(texte, annotations, nom):
    """Positions [début, fin) de chaque annotation, cherchées dans l'ordre d'apparition."""
    positions, curseur = [], 0
    for chaine, type_ in annotations:
        debut = texte.find(chaine, curseur)
        if debut < 0:
            raise ValueError(f"{nom} : « {chaine} » introuvable après la position {curseur}")
        positions.append({"debut": debut, "fin": debut + len(chaine), "type": type_, "texte": chaine})
        curseur = debut + len(chaine)
    return positions


def etiqueter(tokens, entites, nom):
    tags = ["O"] * len(tokens)
    for e in entites:
        dedans = [i for i, (_, d, f) in enumerate(tokens) if d >= e["debut"] and f <= e["fin"]]
        couverture = "".join(tokens[i][0] for i in dedans)
        if not dedans or tokens[dedans[0]][1] != e["debut"] or tokens[dedans[-1]][2] != e["fin"]:
            raise ValueError(f"{nom} : « {e['texte']} » ne tombe pas sur des limites de tokens ({couverture})")
        tags[dedans[0]] = "B-" + e["type"]
        for i in dedans[1:]:
            tags[i] = "I-" + e["type"]
    return tags


phrases = [json.loads(l) for l in (DOSSIER / "maroc_source.jsonl").read_text(encoding="utf8").splitlines() if l.strip()]
conllu = {"fr": [], "en": []}
positions = []
for p in phrases:
    tokens = tokeniser(p["texte"])
    entites = localiser(p["texte"], p["entites"], p["id"])
    pii = localiser(p["texte"], p["pii"], p["id"])
    tags = etiqueter(tokens, entites, p["id"])
    conllu[p["langue"]].append("\n".join(f"{i}\t{m}\t{t}" for i, ((m, _, _), t) in enumerate(zip(tokens, tags))))
    positions.append({"id": p["id"], "langue": p["langue"], "texte": p["texte"], "entites": entites, "pii": pii})

for langue, blocs in conllu.items():
    (DOSSIER / f"maroc_{langue}.conllu").write_text("\n\n".join(blocs) + "\n", encoding="utf8")
with open(DOSSIER / "maroc_positions.jsonl", "w", encoding="utf8") as f:
    for p in positions:
        f.write(json.dumps(p, ensure_ascii=False) + "\n")

for langue in ("fr", "en"):
    sous = [p for p in positions if p["langue"] == langue]
    types = Counter(e["type"] for p in sous for e in p["entites"])
    pii = Counter(e["type"] for p in sous for e in p["pii"])
    sans = sum(not p["entites"] for p in sous)
    print(f"{langue} : {len(sous)} phrases dont {sans} sans entité | entités {dict(types)} | pii {dict(pii)}")

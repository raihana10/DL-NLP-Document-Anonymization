"""Analyse d'erreurs par langue, pour n'importe quel modèle.

Entrée : un fichier JSONL, une phrase par ligne : {"langue", "tokens", "tags", "pred"}
(c'est le format écrit par crf/entrainer_crf.py ; le BiLSTM peut écrire le même).

Chaque entité de référence et chaque entité prédite est rangée dans une catégorie :
  correct          même limites, même type
  erreur de type   mêmes limites, type différent        (« Atlas » ORG prédit LOC)
  délimitation     limites qui se chevauchent, même type (« Salma » au lieu de « Salma Idrissi »)
  type + limites   chevauchement, type et limites différents
  oubli            entité de référence sans aucune prédiction qui la touche   -> risque de fuite
  fausse détection entité prédite qui ne touche aucune entité de référence    -> masquage inutile

Usage : python analyse/erreurs_par_langue.py resultats/crf/c2_0.1_val_predictions.jsonl
Sorties : <nom>_erreurs.md (lisible) et <nom>_erreurs.json (chiffres, pour les figures)
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def entites(tags):
    """Entités IOB2 strictes : (début, fin exclue, type). Un I-X sans B-X devant est ignoré."""
    res, debut, type_ = [], None, None
    for i, t in enumerate(list(tags) + ["O"]):
        if debut is not None and t != "I-" + type_:
            res.append((debut, i, type_))
            debut = None
        if t.startswith("B-"):
            debut, type_ = i, t[2:]
    return res


def classer(gold, pred):
    """Renvoie la liste des (catégorie, entité_ref ou None, entité_prédite ou None) d'une phrase."""
    g, p = entites(gold), entites(pred)
    chevauche = lambda a, b: a[0] < b[1] and b[0] < a[1]
    resultat, utilisees = [], set()
    for e in g:
        touches = [q for q in p if chevauche(e, q)]
        if not touches:
            resultat.append(("oubli", e, None))
            continue
        # la prédiction la plus proche : mêmes limites d'abord, puis même type
        q = max(touches, key=lambda q: ((q[0], q[1]) == (e[0], e[1]), q[2] == e[2]))
        utilisees.update(touches)
        if q == e:
            cat = "correct"
        elif (q[0], q[1]) == (e[0], e[1]):
            cat = "erreur de type"
        elif q[2] == e[2]:
            cat = "délimitation"
        else:
            cat = "type + limites"
        resultat.append((cat, e, q))
    for q in p:
        if q not in utilisees:
            resultat.append(("fausse détection", None, q))
    return resultat


CATEGORIES = ["correct", "oubli", "fausse détection", "erreur de type", "délimitation", "type + limites"]


def analyser(chemin, n_exemples=15):
    compte = defaultdict(Counter)            # langue -> catégorie -> nombre
    par_type = defaultdict(Counter)          # (langue, type ref) -> catégorie
    confusion = defaultdict(Counter)         # langue -> (type ref, type prédit)
    oublis = defaultdict(Counter)            # langue -> texte oublié
    fausses = defaultdict(Counter)           # langue -> texte détecté à tort
    sans_entite = defaultdict(Counter)       # langue -> phrases sans entité / avec fausse détection
    for ligne in Path(chemin).read_text(encoding="utf8").splitlines():
        ex = json.loads(ligne)
        langue, tokens = ex["langue"], ex["tokens"]
        texte = lambda e: " ".join(tokens[e[0]:e[1]])
        if not entites(ex["tags"]):
            sans_entite[langue]["phrases"] += 1
            sans_entite[langue]["avec fausse détection"] += bool(entites(ex["pred"]))
        for cat, e, q in classer(ex["tags"], ex["pred"]):
            compte[langue][cat] += 1
            if e:
                par_type[(langue, e[2])][cat] += 1
            if cat == "erreur de type":
                confusion[langue][(e[2], q[2])] += 1
            if cat == "oubli":
                oublis[langue][f"{texte(e)} ({e[2]})"] += 1
            if cat == "fausse détection":
                fausses[langue][f"{texte(q)} ({q[2]})"] += 1

    lignes = [f"# Analyse d'erreurs : `{Path(chemin).name}`", ""]
    lignes += ["## Répartition des entités par catégorie", "",
               "| Langue | " + " | ".join(CATEGORIES) + " |", "|---" * (len(CATEGORIES) + 1) + "|"]
    for langue in sorted(compte):
        c = compte[langue]
        n_ref = sum(v for k, v in c.items() if k != "fausse détection")
        cellules = [f"{c[k]} ({100 * c[k] / n_ref:.1f} %)" if k != "fausse détection" else str(c[k]) for k in CATEGORIES]
        lignes.append(f"| {langue} | " + " | ".join(cellules) + " |")
    lignes += ["", "Pourcentages calculés sur les entités de référence ; les fausses détections sont un nombre brut.", ""]

    if sans_entite:
        lignes += ["## Phrases sans aucune entité", ""]
        for langue in sorted(sans_entite):
            s = sans_entite[langue]
            lignes.append(f"- {langue} : {s['avec fausse détection']} phrases sur {s['phrases']} "
                          "reçoivent au moins une fausse détection")
        lignes.append("")

    lignes += ["## Taux d'oubli par type (part des entités de référence jamais touchées)", "",
               "| Type | " + " | ".join(sorted(compte)) + " |", "|---" * (len(compte) + 1) + "|"]
    for t in ("PER", "LOC", "ORG", "MISC"):
        cel = []
        for langue in sorted(compte):
            c = par_type[(langue, t)]
            n = sum(c.values())
            cel.append(f"{100 * c['oubli'] / n:.1f} % / {100 * c['correct'] / n:.1f} % juste" if n else "-")
        lignes.append(f"| {t} | " + " | ".join(cel) + " |")
    lignes.append("")

    for langue in sorted(compte):
        lignes += [f"## {langue} : confusions de type les plus fréquentes", ""]
        lignes += [f"- {a} prédit {b} : {n}" for (a, b), n in confusion[langue].most_common(6)]
        lignes += ["", f"## {langue} : entités le plus souvent oubliées", ""]
        lignes += [f"- {t} : {n}" for t, n in oublis[langue].most_common(n_exemples)]
        lignes += ["", f"## {langue} : fausses détections les plus fréquentes", ""]
        lignes += [f"- {t} : {n}" for t, n in fausses[langue].most_common(n_exemples)]
        lignes.append("")

    # Résumé chiffré (versionné) : permet de tracer les figures sans les prédictions
    resume = {
        langue: {
            "categories": {k: compte[langue][k] for k in CATEGORIES},
            "par_type": {t: dict(par_type[(langue, t)]) for t in ("PER", "LOC", "ORG", "MISC")},
            "confusion": [[a, b, n] for (a, b), n in confusion[langue].most_common()],
            "sans_entite": dict(sans_entite[langue]),
        }
        for langue in sorted(compte)
    }
    return "\n".join(lignes), resume


if __name__ == "__main__":
    chemin = Path(sys.argv[1])
    rapport, resume = analyser(chemin)
    base = chemin.name.replace("_predictions.jsonl", "_erreurs")
    chemin.with_name(base + ".md").write_text(rapport, encoding="utf8")
    chemin.with_name(base + ".json").write_text(json.dumps(resume, ensure_ascii=False, indent=2), encoding="utf8")
    print(rapport)
    print(f"\nÉcrit dans {chemin.with_name(base + '.md')} et .json")

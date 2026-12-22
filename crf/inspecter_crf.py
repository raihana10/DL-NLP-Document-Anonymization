"""Ce que le CRF a appris : transitions entre étiquettes et caractéristiques les plus influentes.

Usage : python crf/inspecter_crf.py c2_0.1
Écrit resultats/crf/<nom>_inspection.md
"""
import sys
from collections import Counter
from pathlib import Path

import pycrfsuite

RACINE = Path(__file__).resolve().parent.parent
nom = sys.argv[1]
etiqueteur = pycrfsuite.Tagger()
etiqueteur.open(str(RACINE / "modeles" / f"crf_{nom}.crfsuite"))
info = etiqueteur.info()

transitions = Counter(info.transitions)
etats = Counter(info.state_features)
lignes = [f"# Inspection du CRF `{nom}`", "",
          f"Caractéristiques conservées (poids non nul) : {len(etats)} ; transitions : {len(transitions)}", ""]

lignes += ["## Transitions les plus favorisées", ""]
lignes += [f"- {a} -> {b} : {w:+.2f}" for (a, b), w in transitions.most_common(12)]
lignes += ["", "## Transitions les plus pénalisées (le modèle les évite)", ""]
lignes += [f"- {a} -> {b} : {w:+.2f}" for (a, b), w in transitions.most_common()[-12:]]

for etiquette in ("B-PER", "B-ORG", "B-LOC", "B-MISC", "O"):
    propres = Counter({c: w for (c, e), w in etats.items() if e == etiquette})
    lignes += ["", f"## Indices les plus forts pour {etiquette}", ""]
    lignes += [f"- `{c}` : {w:+.2f}" for c, w in propres.most_common(12)]

sortie = RACINE / "resultats" / "crf" / f"{nom}_inspection.md"
sortie.write_text("\n".join(lignes) + "\n", encoding="utf8")
print("\n".join(lignes))

"""Crée data/indices_train.json : les 100 000 phrases d'entraînement communes à toute l'équipe.

Usage : python scripts/creer_partitions.py
Le tirage utilise une graine fixe : relancer le script redonne exactement le même fichier.
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from discreta.donnees import FICHIER_INDICES, LANGUES, PARTITIONS, TYPES, charger_brut, charger_partition, creer_indices

indices = creer_indices()
FICHIER_INDICES.parent.mkdir(parents=True, exist_ok=True)
FICHIER_INDICES.write_text(json.dumps(indices), encoding="utf8")

print("Quasi-doublons retirés de l'entraînement :", indices["quasi_doublons_retires"])
for langue in LANGUES:
    print(f"{langue} : {len(indices[langue])} phrases d'entraînement retenues")

print("\nPhrases utilisées par partition :")
for p in PARTITIONS:
    exemples = charger_partition(p)
    par_langue = Counter(e["langue"] for e in exemples)
    b = Counter(t for e in exemples for t in e["tags"] if t.startswith("B-"))
    total = sum(b.values())
    repartition = ", ".join(f"{t} {100 * b['B-' + t] / total:.1f} %" for t in TYPES)
    print(f"  {p:5s} fr={par_langue['fr']:6d} en={par_langue['en']:6d} total={len(exemples):6d} | {repartition}")

isoles = sum(
    t.startswith("I-") and (i == 0 or tags[i - 1][2:] != t[2:])
    for l in LANGUES for p in PARTITIONS for _, tags in charger_brut(l, p) for i, t in enumerate(tags)
)
print(f"\nÉtiquettes I isolées réparées en B (tout le corpus) : {isoles}")

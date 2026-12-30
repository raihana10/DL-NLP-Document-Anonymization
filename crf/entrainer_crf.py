"""Baseline CRF : entraînement sur les 100 000 phrases fixes, choix des réglages sur la validation.

Exemples :
  python crf/entrainer_crf.py --nom c2_0.1 --c2 0.1                 # entraîne puis évalue sur la validation
  python crf/entrainer_crf.py --nom essai --sous-ensemble 2000      # essai rapide
  python crf/entrainer_crf.py --nom c2_0.1 --evaluer-seulement --test   # test final, UNE seule fois
  python crf/entrainer_crf.py --nom c2_0.1 --evaluer-seulement --maroc  # généralisation (jeu marocain)

Sorties :
  modeles/crf_<nom>.crfsuite                      poids du modèle (non versionné)
  resultats/crf/<nom>_<partition>_scores.json     scores seqeval (versionné)
  resultats/crf/<nom>_<partition>_predictions.jsonl  prédictions pour l'analyse d'erreurs (non versionné)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pycrfsuite

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
from analyse.metriques import scores_par_langue, tableau
from crf.caracteristiques import caracteristiques_phrase
from discreta.donnees import charger_partition

p = argparse.ArgumentParser()
p.add_argument("--nom", required=True)
p.add_argument("--c1", type=float, default=0.1, help="régularisation L1 (élimine les caractéristiques inutiles)")
p.add_argument("--c2", type=float, default=0.1, help="régularisation L2 (limite la taille des poids)")
p.add_argument("--max-iter", type=int, default=150)
p.add_argument("--minfreq", type=int, default=2, help="fréquence minimale d'une caractéristique")
p.add_argument("--sous-ensemble", type=int, default=0, help="nombre de phrases d'entraînement par langue (0 = toutes)")
p.add_argument("--evaluer-seulement", action="store_true")
p.add_argument("--test", action="store_true", help="évaluer aussi sur le test (à ne faire qu'à la fin)")
p.add_argument("--maroc", action="store_true", help="évaluer aussi sur le jeu complémentaire marocain")
args = p.parse_args()

modele = RACINE / "modeles" / f"crf_{args.nom}.crfsuite"
sortie = RACINE / "resultats" / "crf"
modele.parent.mkdir(exist_ok=True)
sortie.mkdir(parents=True, exist_ok=True)

if not args.evaluer_seulement:
    train = charger_partition("train")
    if args.sous_ensemble:
        train = [e for l in ("fr", "en") for e in [x for x in train if x["langue"] == l][: args.sous_ensemble]]
    entraineur = pycrfsuite.Trainer(verbose=True)  # affiche chaque itération dans le journal
    for e in train:  # ajout phrase par phrase : la mémoire reste raisonnable
        entraineur.append(caracteristiques_phrase(e["tokens"]), e["tags"])
    entraineur.set_params({
        "c1": args.c1,
        "c2": args.c2,
        "max_iterations": args.max_iter,
        "feature.possible_transitions": True,
        # caractéristique vue moins de 2 fois : ignorée (inutile pour généraliser, coûteuse en mémoire)
        "feature.minfreq": args.minfreq,
    })
    debut = time.time()
    print(f"Entraînement sur {len(train)} phrases (c1={args.c1}, c2={args.c2})...", flush=True)
    entraineur.train(str(modele))
    duree = time.time() - debut
    print(f"Terminé en {duree / 60:.1f} min ; {entraineur.logparser.last_iteration['num']} itérations", flush=True)
    (sortie / f"{args.nom}_config.json").write_text(json.dumps({
        **vars(args), "phrases_train": len(train), "duree_min": round(duree / 60, 1)}, indent=2), encoding="utf8")

etiqueteur = pycrfsuite.Tagger()
etiqueteur.open(str(modele))

for partition in ["val"] + (["test"] if args.test else []) + (["maroc"] if args.maroc else []):
    exemples = charger_partition(partition)
    debut = time.time()
    predictions = [etiqueteur.tag(caracteristiques_phrase(e["tokens"])) for e in exemples]
    vitesse = len(exemples) / (time.time() - debut)
    resultats = scores_par_langue(exemples, predictions, reparer=False)  # prédictions évaluées telles quelles, comme le BiLSTM
    (sortie / f"{args.nom}_{partition}_scores.json").write_text(json.dumps(resultats, indent=2), encoding="utf8")
    with open(sortie / f"{args.nom}_{partition}_predictions.jsonl", "w", encoding="utf8") as f:
        for e, pr in zip(exemples, predictions):
            f.write(json.dumps({**e, "pred": pr}, ensure_ascii=False) + "\n")
    print(f"\n== {partition} ({len(exemples)} phrases, {vitesse:.0f} phrases/s) ==")
    print(tableau(resultats))

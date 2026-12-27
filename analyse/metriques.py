"""Scores par entité (seqeval, mode strict IOB2), globaux et par langue.

Version minimale pour la baseline CRF. Le module d'évaluation commun de l'équipe
(seqeval micro / macro / par langue) pourra la remplacer sans changer le format.
"""
from pathlib import Path
import json

from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
from seqeval.scheme import IOB2

from discreta.donnees import TYPES, reparer_bio

OPTS = {"mode": "strict", "scheme": IOB2}


def scores(gold, pred, reparer=True):
    """gold, pred : listes de séquences d'étiquettes. Renvoie micro, macro et détail par type."""
    if reparer:
        gold = [reparer_bio(seq) for seq in gold]
        pred = [reparer_bio(seq) for seq in pred]
    rapport = classification_report(gold, pred, output_dict=True, zero_division=0, **OPTS)
    par_type = {
        t: {k: round(float(rapport[t][k]), 4) for k in ("precision", "recall", "f1-score")}
        | {"support": int(rapport[t]["support"])}
        for t in TYPES if t in rapport
    }
    return {
        "micro": {
            "precision": round(precision_score(gold, pred, average="micro", zero_division=0, **OPTS), 4),
            "recall": round(recall_score(gold, pred, average="micro", zero_division=0, **OPTS), 4),
            "f1": round(f1_score(gold, pred, average="micro", zero_division=0, **OPTS), 4),
        },
        "macro_f1": round(f1_score(gold, pred, average="macro", zero_division=0, **OPTS), 4),
        "par_type": par_type,
    }


def scores_par_langue(exemples, predictions, reparer=True):
    """exemples : dicts avec « langue » et « tags » ; predictions : séquences dans le même ordre."""
    if len(exemples) != len(predictions):
        raise ValueError(
            f"Nombre de phrases différent : {len(exemples)} exemples contre {len(predictions)} prédictions."
        )
    resultat = {"total": scores([e["tags"] for e in exemples], predictions, reparer=reparer)}
    for langue in sorted({e["langue"] for e in exemples}):
        idx = [i for i, e in enumerate(exemples) if e["langue"] == langue]
        resultat[langue] = scores(
            [exemples[i]["tags"] for i in idx],
            [predictions[i] for i in idx],
            reparer=reparer,
        )
    return resultat


def evaluer_fichier_jsonl(chemin, reparer=True):
    """Charge un fichier JSONL (`{"langue", "tokens", "tags", "pred"}`) et calcule `scores_par_langue`."""
    lignes = [
        json.loads(l)
        for l in Path(chemin).read_text(encoding="utf8").splitlines()
        if l.strip()
    ]
    exemples = [{"langue": l["langue"], "tags": l["tags"]} for l in lignes]
    predictions = [l["pred"] for l in lignes]
    return scores_par_langue(exemples, predictions, reparer=reparer)


def tableau(resultats):
    """Résumé lisible : une ligne par langue, avec P/R/F1 micro, F1 macro et rappel PER."""
    lignes = ["| Langue | Précision | Rappel | F1 micro | F1 macro | Rappel PER |", "|---|---|---|---|---|---|"]
    for langue, r in resultats.items():
        m = r["micro"]
        lignes.append(
            f"| {langue} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | "
            f"{r['macro_f1']:.3f} | {r['par_type']['PER']['recall']:.3f} |"
        )
    return "\n".join(lignes)

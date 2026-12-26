"""Tests du module d'évaluation seqeval (mode strict IOB2, micro/macro, par langue)."""
import json

import pytest

pytest.importorskip("seqeval", reason="seqeval non installé (pip install -r requirements-dev.txt)")

from analyse.metriques import evaluer_fichier_jsonl, scores, scores_par_langue, tableau


def test_scores_strict_iob2_limites_et_type():
    gold = [["B-PER", "I-PER", "O", "B-LOC"]]
    # Même limites, mauvais type pour PER -> 0 sur PER, 1 sur LOC
    pred_type = [["B-ORG", "I-ORG", "O", "B-LOC"]]
    res = scores(gold, pred_type)
    assert res["micro"]["f1"] == 0.5
    assert res["par_type"]["PER"]["f1-score"] == 0.0
    assert res["par_type"]["LOC"]["f1-score"] == 1.0

    # Mauvaise délimitation ("Salma" au lieu de "Salma Idrissi") -> 0 en mode strict
    pred_limites = [["B-PER", "O", "O", "B-LOC"]]
    res_lim = scores(gold, pred_limites)
    assert res_lim["par_type"]["PER"]["f1-score"] == 0.0
    assert res_lim["micro"]["f1"] == 0.5


def test_scores_repare_i_isole():
    gold = [["B-PER", "I-PER"]]
    pred = [["I-PER", "I-PER"]]
    res = scores(gold, pred, reparer=True)
    assert res["micro"]["f1"] == 1.0


def test_scores_par_langue_et_tableau():
    exemples = [
        {"langue": "fr", "tags": ["B-PER", "O", "B-LOC"]},
        {"langue": "en", "tags": ["B-PER", "O", "B-ORG"]},
    ]
    preds = [
        ["B-PER", "O", "B-LOC"],
        ["B-PER", "O", "O"],
    ]
    res = scores_par_langue(exemples, preds)
    assert set(res.keys()) == {"total", "fr", "en"}
    assert res["fr"]["micro"]["f1"] == 1.0
    assert res["en"]["par_type"]["PER"]["recall"] == 1.0
    assert res["en"]["par_type"]["ORG"]["recall"] == 0.0

    md = tableau(res)
    assert "| Langue | Précision | Rappel | F1 micro | F1 macro | Rappel PER |" in md
    assert "| total |" in md
    assert "| fr |" in md
    assert "| en |" in md


def test_evaluer_fichier_jsonl(tmp_path):
    fichier = tmp_path / "preds.jsonl"
    lignes = [
        {"langue": "fr", "tokens": ["Salma", "à", "Fès"], "tags": ["B-PER", "O", "B-LOC"], "pred": ["B-PER", "O", "B-LOC"]},
        {"langue": "en", "tokens": ["John", "at", "IBM"], "tags": ["B-PER", "O", "B-ORG"], "pred": ["B-PER", "O", "B-ORG"]},
    ]
    fichier.write_text("\n".join(json.dumps(l) for l in lignes), encoding="utf8")

    res = evaluer_fichier_jsonl(fichier)
    assert res["total"]["micro"]["f1"] == 1.0
    assert res["total"]["macro_f1"] == 1.0
    assert res["fr"]["micro"]["f1"] == 1.0
    assert res["en"]["micro"]["f1"] == 1.0


def test_scores_par_langue_longueurs_differentes():
    with pytest.raises(ValueError):
        scores_par_langue([{"langue": "fr", "tags": ["O"]}], [])

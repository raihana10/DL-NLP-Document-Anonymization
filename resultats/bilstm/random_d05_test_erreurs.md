# Analyse d'erreurs : `random_d05_test_predictions.jsonl`

## Répartition des entités par catégorie

| Langue | correct | oubli | fausse détection | erreur de type | délimitation | type + limites |
|---|---|---|---|---|---|---|
| en | 14960 (76.0 %) | 2196 (11.2 %) | 748 | 1363 (6.9 %) | 759 (3.9 %) | 397 (2.0 %) |
| fr | 19086 (86.1 %) | 1232 (5.6 %) | 652 | 643 (2.9 %) | 820 (3.7 %) | 390 (1.8 %) |

Pourcentages calculés sur les entités de référence ; les fausses détections sont un nombre brut.

## Taux d'oubli par type (part des entités de référence jamais touchées)

| Type | en | fr |
|---|---|---|
| PER | 10.0 % / 77.8 % juste | 4.5 % / 87.7 % juste |
| LOC | 9.7 % / 80.2 % juste | 5.4 % / 89.8 % juste |
| ORG | 10.2 % / 73.0 % juste | 4.8 % / 81.8 % juste |
| MISC | 14.8 % / 71.5 % juste | 9.7 % / 74.2 % juste |

## en : confusions de type les plus fréquentes

- LOC prédit MISC : 184
- PER prédit MISC : 181
- ORG prédit LOC : 139
- MISC prédit LOC : 134
- ORG prédit MISC : 125
- LOC prédit ORG : 118

## en : entités le plus souvent oubliées

- Tigers (ORG) : 16
- Gelfand (PER) : 8
- Cartman (PER) : 8
- Arabs (MISC) : 8
- Test (MISC) : 7
- Strachey (PER) : 7
- Abhidharma (MISC) : 6
- Doctor (MISC) : 5
- US (LOC) : 5
- Lakhmids (LOC) : 5
- Phish (ORG) : 5
- Ducati (ORG) : 5
- Eddington (PER) : 5
- Haman (PER) : 4
- Hezekiah (PER) : 4

## en : fausses détections les plus fréquentes

- God (PER) : 13
- English (MISC) : 5
- European (MISC) : 4
- Parliament (ORG) : 4
- – (MISC) : 3
- Test (MISC) : 3
- Rodnovers (MISC) : 3
- bandy (LOC) : 3
- Bibles (MISC) : 2
- Diptera (MISC) : 2
- World (MISC) : 2
- Dragons (MISC) : 2
- 7000 (LOC) : 2
- Open (MISC) : 2
- International (ORG) : 2

## fr : confusions de type les plus fréquentes

- PER prédit LOC : 111
- ORG prédit LOC : 110
- LOC prédit ORG : 66
- MISC prédit LOC : 50
- MISC prédit ORG : 47
- ORG prédit MISC : 46

## fr : entités le plus souvent oubliées

- bassin Caloris (LOC) : 7
- PKK (ORG) : 7
- MESSENGER (MISC) : 6
- Mariner 10 (MISC) : 6
- États (LOC) : 5
- Moyen Âge (MISC) : 5
- MLS (ORG) : 5
- Ligues majeures (ORG) : 5
- Mundéric (PER) : 4
- Telindus (ORG) : 4
- Chișinău (LOC) : 4
- Sertorius (PER) : 4
- Annecy (LOC) : 4
- Phocas (PER) : 4
- Zviad Gamsakhourdia (PER) : 3

## fr : fausses détections les plus fréquentes

- État (LOC) : 6
- église (LOC) : 4
- États (LOC) : 4
- Marlins (ORG) : 3
- équipe (ORG) : 3
- île de (LOC) : 3
- Dimanche (MISC) : 3
- McDonald' (ORG) : 3
- Dieu (MISC) : 3
- pontificaux (LOC) : 3
- PAC (LOC) : 3
- LNA (LOC) : 3
- Afrikaans (MISC) : 3
- comté (LOC) : 2
- équipe de (ORG) : 2

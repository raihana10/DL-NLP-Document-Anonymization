# Analyse d'erreurs : `random_d05_val_predictions.jsonl`

## Répartition des entités par catégorie

| Langue | correct | oubli | fausse détection | erreur de type | délimitation | type + limites |
|---|---|---|---|---|---|---|
| en | 14901 (75.9 %) | 2116 (10.8 %) | 776 | 1437 (7.3 %) | 745 (3.8 %) | 422 (2.2 %) |
| fr | 19012 (84.0 %) | 1548 (6.8 %) | 650 | 763 (3.4 %) | 915 (4.0 %) | 400 (1.8 %) |

Pourcentages calculés sur les entités de référence ; les fausses détections sont un nombre brut.

## Taux d'oubli par type (part des entités de référence jamais touchées)

| Type | en | fr |
|---|---|---|
| PER | 9.1 % / 79.0 % juste | 6.0 % / 85.5 % juste |
| LOC | 10.0 % / 79.1 % juste | 6.8 % / 86.8 % juste |
| ORG | 9.0 % / 72.9 % juste | 5.9 % / 79.5 % juste |
| MISC | 15.2 % / 70.5 % juste | 9.9 % / 75.2 % juste |

## en : confusions de type les plus fréquentes

- PER prédit MISC : 187
- LOC prédit MISC : 186
- ORG prédit LOC : 162
- ORG prédit MISC : 150
- LOC prédit ORG : 125
- MISC prédit LOC : 121

## en : entités le plus souvent oubliées

- Rodin (PER) : 23
- Assyria (MISC) : 9
- Direct3D (MISC) : 8
- Baháʼís (MISC) : 7
- NHRA (ORG) : 7
- DBMS (MISC) : 7
- Kennedy (PER) : 7
- Gröbner (PER) : 6
- DBMSs (MISC) : 6
- Doraemon (MISC) : 6
- US (LOC) : 5
- – (ORG) : 5
- FINA (ORG) : 5
- Murfreesboro (LOC) : 5
- Shastri (PER) : 5

## en : fausses détections les plus fréquentes

- American (MISC) : 10
- Bollywood (MISC) : 8
- God (PER) : 8
- Indian (MISC) : 5
- Chinese (MISC) : 5
- A. (MISC) : 5
- – (ORG) : 5
- European (MISC) : 4
- British (MISC) : 4
- tier (LOC) : 4
- Asian (MISC) : 4
- Crown (MISC) : 3
- 5-HT (LOC) : 3
- Cabinet (ORG) : 3
- Native (MISC) : 3

## fr : confusions de type les plus fréquentes

- PER prédit LOC : 141
- ORG prédit LOC : 109
- LOC prédit ORG : 93
- MISC prédit LOC : 77
- LOC prédit MISC : 62
- PER prédit MISC : 55

## fr : entités le plus souvent oubliées

- Chilpéric (PER) : 19
- Sigebert (PER) : 10
- État (LOC) : 6
- Galswinthe (PER) : 6
- Renfe (ORG) : 6
- Hirta (LOC) : 5
- Yukito Kishiro (PER) : 5
- caldeira d' Aira (LOC) : 4
- Frédégonde (PER) : 4
- Mérovée (PER) : 4
- Prince (PER) : 4
- Tonkin (LOC) : 4
- Naruto (MISC) : 4
- XMPP (MISC) : 4
- Oloron-Sainte-Marie (LOC) : 4

## fr : fausses détections les plus fréquentes

- Inuits (ORG) : 5
- État (LOC) : 4
- Télétoon (ORG) : 4
- Inuits (LOC) : 3
- province (LOC) : 2
- archipel (LOC) : 2
- LNA (LOC) : 2
- Liquid (MISC) : 2
- musée (LOC) : 2
- genévriers (LOC) : 2
- mâcher (LOC) : 2
- col (LOC) : 2
- montagnes (LOC) : 2
- salons (MISC) : 2
- royaume (LOC) : 2

# Analyse d'erreurs : `random_d05_maroc_predictions.jsonl`

## Répartition des entités par catégorie

| Langue | correct | oubli | fausse détection | erreur de type | délimitation | type + limites |
|---|---|---|---|---|---|---|
| en | 20 (38.5 %) | 14 (26.9 %) | 7 | 6 (11.5 %) | 7 (13.5 %) | 5 (9.6 %) |
| fr | 21 (41.2 %) | 9 (17.6 %) | 9 | 4 (7.8 %) | 8 (15.7 %) | 9 (17.6 %) |

Pourcentages calculés sur les entités de référence ; les fausses détections sont un nombre brut.

## Phrases sans aucune entité

- en : 4 phrases sur 14 reçoivent au moins une fausse détection
- fr : 5 phrases sur 14 reçoivent au moins une fausse détection

## Taux d'oubli par type (part des entités de référence jamais touchées)

| Type | en | fr |
|---|---|---|
| PER | 33.3 % / 22.2 % juste | 27.8 % / 22.2 % juste |
| LOC | 35.3 % / 64.7 % juste | 17.6 % / 70.6 % juste |
| ORG | 6.2 % / 31.2 % juste | 6.2 % / 31.2 % juste |
| MISC | 100.0 % / 0.0 % juste | - |

## en : confusions de type les plus fréquentes

- ORG prédit LOC : 6

## en : entités le plus souvent oubliées

- Tetouan (LOC) : 2
- Fez (LOC) : 1
- Imane Chraibi (PER) : 1
- Marrakesh (LOC) : 1
- Khadija Alaoui (PER) : 1
- Espoir Chefchaouen (ORG) : 1
- Rachid Amrani (PER) : 1
- Anas Lahlou (PER) : 1
- Meknes (LOC) : 1
- Sanae Belkadi (PER) : 1
- Ayoub Sbai (PER) : 1
- Essaouira (LOC) : 1
- Moroccan (MISC) : 1

## en : fausses détections les plus fréquentes

- Please (MISC) : 2
- organising (LOC) : 1
- @ (MISC) : 1
- typos (MISC) : 1
- tomorrow (LOC) : 1
- 0661234567 (LOC) : 1

## fr : confusions de type les plus fréquentes

- ORG prédit LOC : 2
- ORG prédit PER : 1
- PER prédit ORG : 1

## fr : entités le plus souvent oubliées

- Tétouan (LOC) : 1
- Imane Chraibi (PER) : 1
- Khadija Alaoui (PER) : 1
- Anas Lahlou (PER) : 1
- Meknès (LOC) : 1
- Sanae Belkadi (PER) : 1
- Ayoub Sbai (PER) : 1
- Nador (LOC) : 1
- Nador Textiles (ORG) : 1

## fr : fausses détections les plus fréquentes

- M (MISC) : 1
- Merci (ORG) : 1
- courriel (MISC) : 1
- khadija (LOC) : 1
- @ (MISC) : 1
- demain (LOC) : 1
- Mon (MISC) : 1
- 0661234567 (LOC) : 1
- virement (MISC) : 1

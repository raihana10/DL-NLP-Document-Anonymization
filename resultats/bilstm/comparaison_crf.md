# BiLSTM bilingue et référence CRF

Le modèle retenu est `random_d05`, époque 7. Son F1 micro de validation atteint
0,8226 contre 0,8209 pour `random_d03`. Seule la validation a servi à la sélection.
La réévaluation CPU reproduit les cinq mesures globales de validation du GPU.

| Partition | Phrases | F1 micro BiLSTM | F1 micro CRF | Écart en points | Rappel PER BiLSTM | Rappel PER CRF |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 24 190 | 0,8226 | 0,8673 | −4,47 | 0,8270 | 0,9102 |
| Test | 24 275 | 0,8326 | 0,8685 | −3,59 | 0,8317 | 0,9118 |
| Maroc | 70 | 0,4162 | 0,7805 | −36,43 | 0,2222 | 0,9722 |

Sur le test, le F1 micro du BiLSTM atteint 0,8718 en français et 0,7874 en anglais.
Sur le jeu marocain, il atteint 0,4200 en français et 0,4124 en anglais.

## Généralisation au jeu marocain

**Constats vérifiés.** Les deux pipelines utilisent les mêmes indices WikiNEuRal
(50 000 phrases par langue) et le même prétraitement. Aucun ajout de données,
de lexiques ou de règles propres au Maroc n'a été identifié pour le CRF.
Aucune phrase marocaine, exacte ou normalisée, ne recoupe les partitions
WikiNEuRal. Les 70 références du [notebook CRF](../../notebooks/03_jeu_marocain.ipynb)
concordent avec celles du BiLSTM, y compris les tokens, les annotations et l'ordre.
Le recalcul à partir des entités affichées reproduit les scores CRF du dépôt.
Les évaluateurs historiques (`ba1601c` et `6a285bb`) appliquaient le mode IOB2
strict aux prédictions brutes. Avec l'évaluateur actuel, préciser `reparer=False`.

La part de tokens hors vocabulaire (OOV) passe de 3,21 % sur le test WikiNEuRal
à 11,43 % sur le jeu marocain, et de 19,01 % à 63,16 % pour les tokens PER.
Le BiLSTM retrouve 8 des 36 mentions de personnes, contre 35 pour le CRF.
Sur les 34 mentions comportant au moins un token inconnu du BiLSTM, il en
retrouve **6/34 (17,65 %)**, contre **33/34 (97,06 %)** pour le CRF.
Les deux mentions entièrement connues correspondent au même prénom, « Mehdi ».

**Interprétation.** La généralisation à des noms et contextes inhabituels
explique vraisemblablement l'essentiel de l'écart. Avec `min_freq=1`, aucun
des 2 475 920 tokens d'entraînement n'a activé le vecteur partagé `<UNK>`.
Ce vecteur ne distingue ni la casse ni les affixes des mots inconnus. Le CRF
conserve ces indices, la forme des mots et des transitions apprises entre
étiquettes. Le passage de Wikipédia aux courriels et rapports peut aussi jouer.
Chaque phrase d'entraînement contient au moins une entité. Sur les 28 phrases
marocaines sans entité, le BiLSTM produit des fausses détections dans 9 cas,
le CRF dans 2.

**Limites et pistes.** Les poids et les sommes de contrôle du corpus historique
du CRF manquent pour reproduire son exécution et certifier l'identité des données
brutes. Les 35 paires bilingues ne couvrent que 18 noms de personnes distincts.
L'effet de chaque mécanisme reste à mesurer. Des essais contrôlés sur validation
indépendante pourraient comparer fastText, des représentations par caractères,
l'exposition à `<UNK>` pendant l'entraînement et un décodeur CRF.
Une vérification humaine du masquage reste nécessaire.

Voir l'[analyse complète de la généralisation au Maroc](analyse_generalisation_maroc.md)
pour les mesures par langue, les erreurs de délimitation et les contrôles du modèle.

## Reproduction

Depuis la racine, avec les fichiers WikiNEuRal vérifiés et le modèle exporté,
`python -m discreta.training.evaluate` écrit les scores et les prédictions
`random_d05_{val,test,maroc}_{scores.json,predictions.jsonl}` dans ce dossier.
Chaque ligne JSONL conserve `langue`, `indice`, `tokens`, `tags` et `pred`
dans l'ordre des phrases fourni par le chargeur commun. Les JSONL restent hors Git.
Pour l'analyse des erreurs, exécuter par exemple
`python analyse/erreurs_par_langue.py resultats/bilstm/random_d05_test_predictions.jsonl`.

Les [courbes](20261227T163913Z-699c25bc/comparison/learning_curves.png)
et le [bilan des deux expériences](20261227T163913Z-699c25bc/comparison/summary.json)
proviennent de l'exécution Colab d'origine.

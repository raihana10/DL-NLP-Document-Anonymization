# Analyse d'erreurs par langue : CRF et BiLSTM

## Protocole

Les deux modèles sont entraînés sur les mêmes 100 000 phrases et évalués sur les mêmes partitions, avec les
mêmes références : les effectifs par type d'entité sont identiques pour le CRF et le BiLSTM (par exemple
11 433 PER, 15 769 LOC, 6 954 ORG et 7 690 MISC sur le test). Les fichiers du corpus utilisés pour le CRF,
téléchargés le 19/12 et jamais modifiés depuis, passent les sommes de contrôle de la révision WikiNEuRal
utilisée pour le BiLSTM : les données brutes sont identiques. Les prédictions sont évaluées telles quelles
(seqeval strict, IOB2, sans réparation des prédictions) ; pour le CRF, réparer ou non les prédictions
donne exactement les mêmes scores, car ses transitions apprises excluent les `I` isolés.

Chaque entité de référence est classée en une catégorie (`analyse/erreurs_par_langue.py`), et les
catégories n'ont pas la même gravité pour le masquage :

| Catégorie | Conséquence pour le masquage |
|---|---|
| oubli | **fuite** : l'information reste visible |
| délimitation, type + limites | masquage partiel ou débordant |
| erreur de type | souvent sans conséquence, si les types confondus sont tous deux masqués |
| fausse détection | masquage inutile, corrigé à la relecture |

## Test WikiNEuRal

| Modèle | Langue | F1 micro | Correct | **Oubli** | Erreur de type | Délimitation | Type + limites | Fausses détections |
|---|---|---|---|---|---|---|---|---|
| CRF | français | 0,906 | 90,8 % | **1,5 %** | 4,2 % | 2,3 % | 1,3 % | 498 |
| CRF | anglais | 0,825 | 82,0 % | **3,7 %** | 10,6 % | 2,4 % | 1,3 % | 465 |
| BiLSTM | français | 0,872 | 86,1 % | **5,6 %** | 2,9 % | 3,7 % | 1,8 % | 652 |
| BiLSTM | anglais | 0,787 | 76,0 % | **11,2 %** | 6,9 % | 3,9 % | 2,0 % | 748 |

*Pourcentages calculés sur les entités de référence ; fausses détections en nombre brut.*

**Les deux modèles se trompent différemment.**
- Le BiLSTM **classe mieux** ce qu'il trouve : il fait environ un tiers d'erreurs de type en moins que le CRF,
  dans les deux langues (2,9 % contre 4,2 % en français, 6,9 % contre 10,6 % en anglais). Il exploite le contexte
  de toute la phrase, là où le CRF ne voit que deux mots de chaque côté.
- Il **oublie trois fois plus** d'entités (5,6 % contre 1,5 % en français, 11,2 % contre 3,7 % en anglais) et produit
  davantage de fausses détections. Pour un outil de masquage, c'est le compromis le plus coûteux : un oubli
  est une fuite, une erreur de type est le plus souvent masquée quand même.

**Taux d'oubli par type (test)**

| Type | CRF FR | CRF EN | BiLSTM FR | BiLSTM EN |
|---|---|---|---|---|
| PER | 0,5 % | 2,1 % | 4,5 % | 10,0 % |
| LOC | 0,8 % | 2,3 % | 5,4 % | 9,7 % |
| ORG | 2,3 % | 4,2 % | 4,8 % | 10,2 % |
| MISC | 5,1 % | 6,7 % | 9,7 % | 14,8 % |

En anglais, le BiLSTM laisse passer une personne sur dix, contre une sur cinquante pour le CRF.

**L'anglais est plus difficile pour les deux modèles**, mais pas pour la même raison :
- pour le CRF, l'écart vient des **erreurs de type** (10,6 % contre 4,2 %). Les entités anglaises sont souvent
  prises pour des lieux (PER→LOC 295, MISC→LOC 290, ORG→LOC 244) ;
- pour le BiLSTM, il vient des **oublis** (11,2 % contre 5,6 %). Ses confusions anglaises vont surtout vers MISC
  (LOC→MISC 184, PER→MISC 181).

Les causes communes probables sont celles de l'analyse exploratoire : MISC est plus large en anglais (23 % des
entités contre 12 %, langues et nationalités annotées) et, en anglais, les mois, les titres et les noms d'œuvres
prennent une majuscule, ce qui rend la casse moins informative.

Les entités les plus souvent oubliées par le BiLSTM sont des noms rares ou propres à un domaine (« Tigers »,
« Gelfand », « Strachey » en anglais ; « bassin Caloris », « PKK », « Telindus » en français) : des mots peu
vus à l'entraînement, que le BiLSTM représente mal (voir ci-dessous).

## Jeu marocain

| Modèle | Langue | F1 micro | Correct | **Oubli** | Erreur de type | Délimitation | Type + limites | Phrases sans entité touchées |
|---|---|---|---|---|---|---|---|---|
| CRF | français | 0,752 | 74,5 % | **0,0 %** | 15,7 % | 5,9 % | 3,9 % | 1 sur 14 |
| CRF | anglais | 0,808 | 80,8 % | **0,0 %** | 13,5 % | 1,9 % | 3,8 % | 1 sur 14 |
| BiLSTM | français | 0,420 | 41,2 % | **17,6 %** | 7,8 % | 15,7 % | 17,6 % | 5 sur 14 |
| BiLSTM | anglais | 0,412 | 38,5 % | **26,9 %** | 11,5 % | 13,5 % | 9,6 % | 4 sur 14 |

Hors de Wikipédia, l'écart devient très net :
- le CRF **n'oublie aucune entité** ; le BiLSTM oublie complètement 11 personnes sur 36 (5 en français, 6 en anglais) ;
- le BiLSTM touche 9 phrases sans entité sur 28, contre 2 pour le CRF ;
- ses délimitations sont souvent partielles : dans « Salma Idrissi travaille chez Atlas Conseil à Tétouan »,
  l'application déployée détecte « Salma » mais pas « Idrissi », et classe « Tétouan » comme organisation.

**Explication.** Le BiLSTM représente chaque mot par un vecteur appris. Un mot absent du vocabulaire reçoit le
vecteur commun `<UNK>`, qui ne dit rien de sa casse ni de ses affixes. Or 63 % des tokens de personnes du jeu
marocain sont inconnus du vocabulaire, contre 19 % sur le test WikiNEuRal (mesures de l'analyse de
généralisation, `resultats/bilstm/analyse_generalisation_maroc.md`). Le CRF, lui, décrit chaque mot par sa
forme (`Xx`), ses préfixes et suffixes et ses voisins : un nom inconnu commençant par une majuscule reste
reconnaissable comme entité, même si son type est parfois faux. Sur les noms de personnes totalement inconnus,
le CRF en retrouve 11 sur 12, le BiLSTM aucun.

## Conséquences pour l'application

1. **Le choix du modèle déployé.** Le BiLSTM retenu (dropout 0,5) obtient un F1 inférieur au CRF sur toutes les
   partitions, et surtout un rappel bien plus faible sur les noms inconnus, c'est-à-dire sur l'usage visé
   (courriels et documents contenant des noms marocains). La relecture humaine prévue par l'application
   reste indispensable, et doit être signalée clairement à l'utilisateur.
2. **Les pistes d'amélioration** découlent directement de cette analyse : des représentations qui voient
   l'intérieur des mots (embeddings fastText, déjà prévus, ou représentations par caractères), l'exposition
   au vecteur `<UNK>` pendant l'entraînement (remplacer aléatoirement des mots rares), un décodeur CRF au-dessus
   du BiLSTM, ou la combinaison des détections des deux modèles pour réduire les oublis.

## Limites

Le jeu marocain compte 103 entités : une entité de plus ou de moins déplace le F1 d'environ un point, et
36 personnes ne couvrent que 18 noms distincts. Les chiffres marocains sont des tendances. Une partie des
erreurs mesurées sur WikiNEuRal vient de l'annotation automatique elle-même (par exemple « Premier » de
« Premier ministre » annoté PER), de la même façon pour les deux modèles.

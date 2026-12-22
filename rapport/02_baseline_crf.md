# Modèle de référence : CRF

## Principe

Un champ aléatoire conditionnel (CRF linéaire) attribue une étiquette à chaque token en tenant compte
de toute la séquence. Il apprend deux familles de poids :
- des **poids d'état**, qui relient une caractéristique du token (par exemple « commence par une majuscule »
  ou « le mot précédent est *chez* ») à une étiquette ;
- des **poids de transition** entre deux étiquettes consécutives, qui lui apprennent la grammaire BIO
  (`B-PER` est suivi de `I-PER`, jamais de `I-LOC`).

La séquence prédite est celle qui maximise le score global (algorithme de Viterbi), et non une suite de
décisions token par token. Le CRF ne « comprend » pas les mots : il ne voit que les caractéristiques
qu'on lui fournit. C'est ce qui en fait une référence utile pour mesurer l'apport du Deep Learning, qui
apprend lui-même ses représentations.

## Caractéristiques

Pour chaque token (`crf/caracteristiques.py`) :
- le mot en minuscules, ses préfixes et suffixes de 2 et 3 caractères, sa longueur ;
- sa **forme** (« Tétouan » devient `Xx`, « 2026 » devient `d`), la présence d'une majuscule initiale, de
  majuscules seules, de chiffres, d'un trait d'union ou d'une apostrophe ;
- sa position (début ou fin de phrase) ;
- le contexte : les mots à distance 1 et 2, ainsi que la forme, le suffixe et la casse des voisins immédiats.

Aucune caractéristique n'indique la langue : un seul modèle traite le français et l'anglais, comme le
BiLSTM, et l'application ne connaît pas la langue du texte à l'avance.

Une première version utilisait aussi les bigrammes de mots (« new|york »). Avec trois entraînements
en parallèle, elle saturait la mémoire de la machine (8 Go) : l'optimiseur L-BFGS conserve plusieurs
copies d'un vecteur de poids dont la taille vaut « nombre de caractéristiques × 9 ». Nous avons retiré les
bigrammes et ignoré les caractéristiques vues une seule fois (`minfreq = 2`). Il reste 433 682
caractéristiques, et l'entraînement d'un modèle prend environ 20 minutes sur CPU.

## Entraînement et choix des réglages

L'entraînement utilise `python-crfsuite`, l'optimiseur L-BFGS, 150 itérations, et les 100 000 phrases
d'entraînement fixes. Nous faisons varier la régularisation L2 (`c2`), qui limite la taille des poids et
donc le surapprentissage, à régularisation L1 constante (`c1 = 0,1`). L1 met à zéro les caractéristiques
inutiles : sur 433 682, le modèle retenu n'en garde que 146 254.

| c2 | Précision | Rappel | F1 micro | F1 macro | Rappel PER |
|---|---|---|---|---|---|
| 0,01 | 0,861 | 0,860 | 0,860 | 0,842 | 0,906 |
| **0,1** | **0,870** | **0,865** | **0,867** | **0,850** | **0,910** |
| 1,0 | 0,861 | 0,853 | 0,857 | 0,839 | 0,899 |

*Scores seqeval stricts sur la validation (24 190 phrases).*

![F1 micro selon c2 sur la validation](figures/crf_choix_c2.png)

La courbe a la forme attendue. Avec trop peu de régularisation (0,01), le modèle s'ajuste aux
particularités de l'entraînement ; avec trop (1,0), il ne peut plus utiliser assez ses caractéristiques
(sous-apprentissage). Nous retenons `c2 = 0,1`, choisi **uniquement sur la validation**.

## Résultats sur le test

| Langue | Précision | Rappel | F1 micro | F1 macro | Rappel PER |
|---|---|---|---|---|---|
| Total | 0,871 | 0,866 | **0,869** | 0,855 | 0,912 |
| Français | 0,905 | 0,908 | 0,906 | 0,882 | 0,948 |
| Anglais | 0,831 | 0,820 | 0,825 | 0,822 | 0,869 |

| Type | Précision | Rappel | F1 | Entités |
|---|---|---|---|---|
| PER | 0,913 | 0,912 | 0,912 | 11 433 |
| LOC | 0,882 | 0,906 | 0,893 | 15 769 |
| ORG | 0,856 | 0,809 | 0,832 | 6 954 |
| MISC | 0,795 | 0,771 | 0,783 | 7 690 |

![F1 par type et par langue sur le test](figures/crf_f1_type_langue.png)

Le score du test (0,869) est très proche de celui de la validation (0,867). Le choix de `c2` n'a donc pas
surajusté la validation, et le score est une estimation fiable. La hiérarchie des types suit la
fréquence et la cohérence des catégories : PER, bien marqué par la casse et les prénoms, est le mieux
reconnu ; ORG, rare, et MISC, catégorie hétérogène (langues, œuvres, événements, nationalités), le sont
moins bien.

## Analyse d'erreurs par langue

Chaque entité est classée en six catégories (`analyse/erreurs_par_langue.py`). L'**oubli**, une entité
qu'aucune prédiction ne touche, est l'erreur la plus grave pour le masquage, car l'information
fuit. Une **erreur de type** est moins grave : si PER et ORG sont tous deux masqués, l'entité est masquée
quand même.

| Langue (test) | Correct | Oubli | Erreur de type | Délimitation | Type + limites | Fausses détections |
|---|---|---|---|---|---|---|
| Anglais | 82,0 % | 3,7 % | 10,6 % | 2,4 % | 1,3 % | 465 |
| Français | 90,8 % | 1,5 % | 4,2 % | 2,3 % | 1,3 % | 498 |

![Erreurs par catégorie et par langue](figures/crf_erreurs_langue.png)

L'écart entre langues (F1 0,906 contre 0,825) vient surtout des **erreurs de type**, 2,5 fois plus
fréquentes en anglais. Les confusions principales en anglais sont PER prédit LOC (295), MISC prédit LOC
(290) et ORG prédit LOC (244). Deux causes probables, à confirmer avec le BiLSTM :
- la catégorie MISC est plus large en anglais (23 % des entités contre 12 % en français), notamment parce que les
  nationalités et les langues y sont annotées (« English » est l'entité la plus souvent oubliée) ;
- en anglais, les adjectifs et les noms communs prennent rarement la majuscule, mais les titres et les
  noms d'œuvres en prennent beaucoup : la majuscule distingue moins bien les types.

Les oublis restent rares dans les deux langues (1,5 % et 3,7 %), et ils touchent surtout MISC et ORG ; ceux
de PER sont de 0,5 % en français et 2,1 % en anglais.

![Confusions de type par langue (même échelle de couleur)](figures/crf_confusions_type.png)

Une partie des « erreurs » vient de l'annotation automatique elle-même : dans « le Premier ministre Jacques
Chirac », la référence étiquette *Premier* comme une personne. Les scores sont donc légèrement
sous-estimés, de la même façon pour tous les modèles, ce qui ne fausse pas la comparaison.
Les figures et des exemples d'erreurs sont commentés dans `notebooks/02_baseline_crf.ipynb`.

## Bilan

Le CRF atteint un F1 de 0,869 sur le test avec un rappel PER de 0,912. C'est une référence exigeante,
que le BiLSTM devra dépasser, en particulier sur l'anglais, où les erreurs de type sont 2,5 fois plus
fréquentes qu'en français.

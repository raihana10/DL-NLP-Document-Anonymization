# Généralisation : jeu complémentaire marocain

## Construction

WikiNEuRal est fait de phrases de Wikipédia : style encyclopédique, peu de noms marocains (« Maroc » apparaît
dans 215 phrases françaises contre 2 683 pour « France »), et aucune phrase sans entité. Pour mesurer ce que
les modèles valent hors de ce cadre, nous avons rédigé 70 phrases fictives dans le registre des courriels et des
rapports (`data/complementaire/maroc_source.jsonl`) :
- 35 phrases en français et leurs 35 équivalents en anglais, pour comparer les langues à contenu égal ;
- 103 entités (36 PER, 34 LOC, 32 ORG, 1 MISC) : noms de personnes fictifs, villes et organisations marocaines ;
- **28 phrases sans aucune entité** (40 %) : le seul moyen de mesurer les fausses détections, que WikiNEuRal
  ne permet pas d'évaluer ;
- des e-mails, des numéros de téléphone, un numéro de CIN et un mot de passe, annotés à part pour
  l'évaluation des expressions régulières ; ils sont étiquetés `O` pour le modèle.

Les annotations suivent les conventions de WikiNEuRal, y compris leurs différences entre langues : « Moroccan »
est MISC en anglais, « marocains » est `O` en français, et les titres (« M. », « Dr. ») restent hors entité.
Les entités sont annotées par leur texte, dans leur ordre d'apparition ; un script
(`scripts/construire_jeu_maroc.py`) découpe les phrases en tokens, vérifie que chaque entité tombe sur des
limites de tokens et produit les fichiers au format de WikiNEuRal ainsi que les positions en caractères. Le jeu
sert uniquement à l'évaluation, jamais à l'entraînement ni au choix des réglages.

## Résultats du CRF

| Langue | Précision | Rappel | F1 micro | F1 macro | Rappel PER |
|---|---|---|---|---|---|
| Total | 0,784 | 0,777 | 0,780 | 0,692 | 0,972 |
| Français | 0,760 | 0,745 | 0,752 | 0,710 | 1,000 |
| Anglais | 0,808 | 0,808 | 0,808 | 0,725 | 0,944 |

![Rappel du CRF par type, Wikipédia contre jeu marocain](figures/crf_maroc_rappel_type.png)

Hors de Wikipédia, le F1 baisse de 0,869 à 0,780. Le détail est pourtant rassurant pour le masquage :
- **aucune entité n'est oubliée** (0 sur 103), et les personnes sont presque toutes reconnues (rappel PER 0,972) ;
- sur 28 phrases sans entité, deux seulement reçoivent une fausse détection, à chaque fois sur le numéro de
  CIN « AB123456 », que les expressions régulières traiteront de toute façon comme CIN ;
- la baisse vient presque entièrement des **organisations** (rappel 0,41) : « Atlas Conseil », « Rif
  Logistique », « Nador Textiles » ou « Détroit Services » sont prédites PER. Ces noms sont absents du
  corpus ; le CRF ne dispose alors que de leur forme (`Xx Xx`), et dans WikiNEuRal, deux mots à
  majuscule consécutifs désignent le plus souvent une personne. Le contexte (« chez », « la société »)
  ne suffit pas à corriger ce biais ;
- quelques erreurs de limites montrent que le modèle a appris la structure des noms d'organisations
  encyclopédiques : « Clinique Al Amal d'El Jadida » est pris en entier, de même que « ENSA de Tétouan ».
  À l'inverse, « Office national des aéroports » est réduit à « Office » : dans l'application,
  « national des aéroports » resterait visible. Ce **masquage partiel** est plus gênant qu'une erreur de type.

Pour l'application, les erreurs de type sont peu coûteuses tant que PER, ORG et LOC sont masqués ensemble.
Elles deviennent visibles si l'utilisateur ne masque que les personnes : les organisations prédites PER
seraient alors masquées à tort.

## Limite

Le jeu compte 103 entités : une seule entité de plus ou de moins déplace le F1 d'environ un point. Ces
résultats indiquent des **tendances** (les organisations inconnues sont le point faible, les oublis sont
rares) et non des mesures précises. Le détail phrase par phrase est présenté dans
`notebooks/03_jeu_marocain.ipynb`.

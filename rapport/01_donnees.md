# Données

## Corpus

Nous utilisons les parties française et anglaise de WikiNEuRal (Tedeschi et al., 2021), un corpus de
phrases de Wikipédia annotées automatiquement pour la reconnaissance d'entités nommées à l'aide de
BabelNet et d'un modèle BERT. Chaque phrase est une suite de tokens, et chaque token porte une étiquette
au format BIO parmi neuf : `O`, puis `B-` et `I-` pour les personnes (PER), les lieux (LOC), les
organisations (ORG) et les divers (MISC). Le corpus est distribué sous licence CC BY-NC-SA 4.0, ce qui
convient à un usage académique non commercial.

## Analyse exploratoire

L'analyse porte sur le corpus complet (241 985 phrases, 5 953 456 tokens). Elle se trouve dans
`notebooks/01_analyse_exploratoire.ipynb`.

**Distribution des classes.** 87,7 % des tokens sont étiquetés `O`. Parmi les entités, LOC est la plus
fréquente (39 %), suivie de PER (30 %), MISC (17 %) et ORG (13 %). Les deux langues ne se ressemblent pas :
MISC représente 23 % des entités en anglais contre 12 % en français, et LOC 44 % en français contre 34 %
en anglais. Avec une telle dominance de `O`, un modèle qui n'étiquette jamais rien aurait 87,7 %
d'accuracy. Nous évaluons donc au niveau de l'entité complète (F1 seqeval) et rapportons aussi le F1
macro, qui donne à ORG, la catégorie la plus rare, le même poids qu'aux autres.

**Longueur des phrases.** Une phrase compte 24,6 tokens en moyenne (médiane 22). 99 % des phrases ont au
plus 65 tokens, et la plus longue en a 239. Cette information sert à dimensionner les batchs du BiLSTM.

**Qualité.** Le corpus ne contient aucun doublon exact. Nous avons repéré trois défauts :
1. 273 phrases d'entraînement sont presque identiques (à la casse, la ponctuation ou les chiffres près) à une
   phrase de validation ou de test. Les garder aurait fait fuir de l'information vers l'évaluation et
   gonflé les scores ; elles sont exclues du tirage.
2. 5 640 étiquettes `I-X` ne suivent ni `B-X` ni `I-X` (moins de 0,1 % des tokens). C'est une trace de
   l'annotation automatique. Nous les convertissons en `B-X`, ce qui donne un IOB2 valide, condition
   de l'évaluation stricte.
3. Deux apostrophes coexistent (13 281 tokens avec `’`, 131 249 avec `'`). Sans correction, `l’` et `l'`
   seraient deux mots distincts du vocabulaire. Nous remplaçons `’` par `'`. Le remplacement se fait
   caractère pour caractère, donc les positions dans le texte, utilisées pour le masquage, sont conservées.

**Biais.**
- Aucune phrase n'est dépourvue d'entité : le modèle n'apprend jamais qu'une phrase peut n'en contenir
  aucune, d'où un risque de fausses détections sur des textes ordinaires.
- Le contexte marocain est peu représenté : « Maroc » apparaît dans 215 phrases françaises contre
  2 683 pour « France ».
- Le style est encyclopédique, éloigné de celui des courriels et des rapports.
- Les conventions diffèrent entre les langues : « Greek » est annoté MISC dans 527 occurrences sur 535 en anglais, alors que
  « grec » est annoté `O` dans 191 cas sur 192 en français.

## Partitions

Nous conservons les partitions des auteurs. Pour l'entraînement, nous tirons 50 000 phrases par langue
avec une graine fixe (42), parmi les 193 247 restantes une fois les quasi-doublons retirés. Ce choix donne
le même poids aux deux langues et garde un temps de calcul raisonnable. La répartition des types d'entités
dans l'échantillon (PER 30,2 %, LOC 39,7 %, ORG 12,6 %, MISC 17,5 %) est identique à un dixième de point
près à celle du corpus. Les indices tirés sont enregistrés dans `data/indices_train.json`, de sorte que
tous les modèles sont entraînés sur exactement les mêmes phrases.

| Partition | Français | Anglais | Total | Usage |
|---|---|---|---|---|
| Entraînement | 50 000 | 50 000 | 100 000 | apprentissage |
| Validation | 12 600 | 11 590 | 24 190 | choix des réglages |
| Test | 12 678 | 11 597 | 24 275 | évaluation finale, une seule fois |

## Jeu complémentaire marocain

Pour mesurer la généralisation hors de Wikipédia, nous avons rédigé 70 phrases fictives (35 en français,
35 en anglais) dans le registre des courriels et des rapports. Elles contiennent des noms, des
organisations et des villes marocains. 28 phrases ne contiennent aucune entité : c'est le seul moyen de
mesurer les fausses détections que le corpus ne permet pas d'évaluer. Le jeu comprend aussi des
e-mails, des numéros de téléphone, un numéro de CIN et un mot de passe, annotés à part pour évaluer
les règles. Les annotations suivent les conventions de WikiNEuRal, y compris leurs différences entre
langues (« Moroccan » MISC, « marocains » `O`). Ce jeu sert uniquement à l'évaluation, jamais à
l'entraînement ni au choix des réglages.

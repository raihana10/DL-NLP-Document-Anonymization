# Discreta : récapitulatif de mon travail (MOHITO Raihana)

Ce document résume ce que j'ai réalisé, pourquoi, comment le vérifier, les explications à connaître pour
la soutenance, et ce qu'il me reste à faire. Les chiffres viennent des fichiers du dépôt.

---

## 0. Vue d'ensemble

**Le projet.** Discreta repère les informations personnelles dans des textes français et anglais pour aider à
les masquer avant un partage : personnes, organisations et lieux par un modèle de NER (BiLSTM, comparé à un
CRF), e-mails et téléphones par expressions régulières. L'outil assiste la relecture humaine, il ne la
remplace pas.

**Mes tâches (Gantt) et leur état au 22/12/2026**

| Tâche | Dates | État | Où |
|---|---|---|---|
| Analyse exploratoire du corpus | 17-18/12 | ✅ | `notebooks/01_analyse_exploratoire.ipynb` |
| Échantillonnage et partitions fixes | 18-19/12 | ✅ PR #1 | `discreta/donnees.py`, `data/indices_train.json` |
| Baseline CRF | 20-22/12 | ✅ PR #2 | `crf/`, `analyse/`, `notebooks/02_baseline_crf.ipynb` |
| Jeu complémentaire marocain | 21-23/12 | ✅ PR #3 (relecture de l'équipe à faire) | `data/complementaire/`, `notebooks/03_jeu_marocain.ipynb` |
| Conteneurisation Docker | 25-26/12 | 🟡 fichiers prêts, build réel à faire | `Dockerfile`, `docker-compose.yml` |
| Tests de robustesse | 26-27/12 | 🟡 27 tests écrits, à lancer sur la vraie API | `tests/test_robustesse_api.py` |
| Déploiement sur Render | 27-28/12 | 🟡 `render.yaml` prêt, déploiement à faire | `render.yaml` |
| Analyse d'erreurs par langue | 27-28/12 | 🟡 faite pour le CRF, à faire pour les BiLSTM | `analyse/erreurs_par_langue.py` |
| README | 28/12 | 🟡 écrit, à compléter (adresse Render, scores BiLSTM) | `README.md` |
| Rédaction : données, CRF, déploiement | 27-28/12 | 🟡 brouillons écrits | `rapport/` |
| Relecture et vérification du rapport | 29-30/12 | ⬜ | |

**Organisation du dépôt**

```
discreta/donnees.py          chargeur commun (toute l'équipe)
data/indices_train.json      les 100 000 phrases d'entraînement fixes
data/complementaire/         jeu marocain (source lisible + fichiers générés)
scripts/                     création des partitions, construction du jeu marocain
crf/                         caractéristiques, entraînement, inspection du CRF
analyse/                     scores seqeval, analyse d'erreurs (pour tout modèle)
notebooks/                   01 analyse exploratoire, 02 résultats CRF, 03 jeu marocain
resultats/crf/               scores, analyses d'erreurs, poids appris (versionnés)
rapport/                     rédaction + figures
tests/                       données, jeu marocain, robustesse de l'API
docs/contrat_api.md          accord avec Oumaima sur l'API
Dockerfile, docker-compose.yml, render.yaml   déploiement
```

**Méthode de travail.** Une étape = une branche = une PR, que j'ai relue, testée puis commitée moi-même.

---

## 1. Étape 1 : les données

### Pourquoi
Tous les modèles (mon CRF, le BiLSTM d'Aya, la variante fastText d'Oumaima) seront comparés dans un même
tableau. La comparaison n'est juste que si :
1. **ils voient les mêmes phrases** : sinon un écart de score pourrait venir du tirage, pas du modèle ;
2. **ils subissent les mêmes corrections** ;
3. **aucune phrase du test ne fuit vers l'entraînement**.

### Analyse exploratoire : les chiffres à connaître
| Mesure | Valeur | Conséquence |
|---|---|---|
| Taille | 241 985 phrases, 5 953 456 tokens (FR + EN) | |
| Tokens `O` | 87,7 % | l'accuracy est trompeuse : un modèle qui répond toujours `O` aurait 87,7 % ; on utilise le **F1 par entité** |
| Répartition des entités | LOC 39 %, PER 30 %, MISC 17 %, ORG 13 % | ORG est rare : on rapporte aussi le **F1 macro** |
| MISC | 23 % des entités en anglais, 12 % en français | les langues n'annotent pas pareil |
| Longueur | moyenne 24,6 tokens, médiane 22, 99 % ≤ 65, max 239 | utile pour les batchs du BiLSTM |
| Doublons exacts | 0 | |
| Quasi-doublons train ↔ val/test | 273 | retirés (fuite) |
| `I` isolés | 5 640 (< 0,1 % des tokens) | réparés en `B` |
| Apostrophes | 13 281 tokens avec `’`, 131 249 avec `'` | normalisées |
| Phrases sans entité | 0 | risque de fausses détections → jeu marocain |
| « Maroc » / « France » | 215 / 2 683 phrases françaises | noms marocains rares → jeu marocain |
| « Greek » / « grec » | MISC (527 sur 535) / `O` (191 sur 192) | conventions différentes entre langues |

### Les décisions
- **Quasi-doublons.** Exemple réel retiré de l'entraînement :
  > train : *Sur Metacritic , il obtient un score de **54** / 100 sur la base de **32** critiques collectées .*
  > validation : *Sur Metacritic , il obtient un score de **65** / 100 sur la base de **24** critiques collectées .*

  Seuls les chiffres changent. La fonction `forme_simple` met en minuscules et retire ponctuation et chiffres :
  deux phrases de même forme sont des quasi-doublons. 273 phrases retirées (203 FR, 70 EN), donc le tirage se
  fait parmi **193 247** phrases (et non 193 520 comme dans la fiche).
- **`I` isolés → `B`** : `O I-PER I-PER` devient `O B-PER I-PER`. seqeval en mode strict exige un IOB2 valide.
- **`’` → `'`** : sinon `l’` et `l'` sont deux mots différents pour le vocabulaire. Un caractère remplace un
  caractère, donc **les positions dans le texte ne bougent pas** (essentiel pour le masquage).
- **Tirage** : 50 000 phrases par langue, graine 42. Même poids aux deux langues, calcul raisonnable. La graine
  rend le tirage **reproductible** : `random.Random(42).sample(...)` donne toujours le même résultat.
- **Validation et test** gardés en entier. Validation = choisir les réglages ; test = une seule fois, à la fin.

### Les fonctions de `discreta/donnees.py`
| Fonction | Rôle |
|---|---|
| `lire_conllu` | lit `position \t mot \t étiquette`, une ligne vide termine la phrase |
| `charger_brut` | télécharge le fichier au premier appel (corpus non versionné) |
| `normaliser_token` | `’` → `'` |
| `reparer_bio` | `I-X` isolé → `B-X` |
| `forme_simple` | forme d'une phrase pour repérer les quasi-doublons |
| `creer_indices` | retire les quasi-doublons puis tire 50 000 phrases par langue |
| `charger_partition` | point d'entrée commun : `"train"`, `"val"`, `"test"`, `"maroc"` |

### Vérification
```powershell
python scripts/creer_partitions.py          # {'fr': 203, 'en': 70} quasi-doublons, 50 000 par langue
python -m pytest tests/test_donnees.py -v   # 9 tests réussis
Get-FileHash data\indices_train.json        # 70A1EA64BF55... identique à chaque exécution et sur Colab
```
Sans les corrections, la répartition de l'échantillon (PER 30,2 %, LOC 39,7 %, ORG 12,6 %, MISC 17,5 %) est
identique à celle du notebook : c'est bien le même tirage.

### Faut-il y revenir ?
Non : l'étape est **figée**. Changer les indices après les entraînements obligerait à tout réentraîner. Seules
exceptions, à régler tôt : le tokenizer d'Oumaima doit appliquer `normaliser_token` ; si le calcul manque, on
réduit `TAILLE_TRAIN` (sans toucher à val/test) et on réentraîne aussi le CRF.

---

## 2. Étape 2 : la baseline CRF

### Pourquoi
La fiche demande de **mesurer l'apport du Deep Learning**. Sans référence, un F1 de 0,88 pour le BiLSTM ne
dirait rien. Le CRF est la méthode classique de référence en NER.

### Qu'est-ce qu'un CRF ? (à savoir expliquer)
**CRF = Conditional Random Field**, ici un **CRF linéaire** : il étiquette **une phrase entière d'un coup**.

**Le problème qu'il résout.** Un classifieur qui décide mot par mot peut produire `Atlas`→B-PER, `Conseil`→I-ORG :
chaque décision est plausible, l'ensemble est incohérent. En NER, les étiquettes voisines dépendent les unes
des autres.

**Le score d'une séquence**

$$\text{score}(x, y) = \sum_i \Big[\sum_k w_k f_k(y_i, x, i) + T(y_{i-1}, y_i)\Big]
\qquad P(y \mid x) = \frac{e^{\text{score}(x,y)}}{\sum_{y'} e^{\text{score}(x,y')}}$$

- **Poids d'état** $w_k f_k$ : une caractéristique du token (le mot, sa forme, le mot précédent…) associée à
  une étiquette ;
- **Poids de transition** $T$ : un poids par paire d'étiquettes voisines = la grammaire BIO ;
- le dénominateur $Z(x)$ additionne toutes les séquences possibles pour obtenir une probabilité.

**Exemple chiffré « Atlas Conseil »** (transitions = vrais poids du modèle, poids d'état inventés) :

| Séquence | État | Transition | Total |
|---|---|---|---|
| `B-ORG I-ORG` | 1,0 + 1,5 | +9,75 | 12,25 |
| `B-PER I-PER` | 2,0 (forme `Xx`) + 0,5 | +11,17 | **13,67** ← gagne |
| `B-PER I-ORG` | 2,0 + 1,5 | très négatif | ≈ 0 ← éliminée |

La séquence incohérente est éliminée par la transition. « Atlas » étant inconnu, seule sa forme `Xx Xx` compte,
et elle ressemble à un nom de personne : c'est exactement l'erreur du jeu marocain. Le contexte (« chez »)
pourrait corriger, mais ici il ne pèse pas assez.

**Trouver la meilleure séquence : Viterbi.** 25 tokens et 9 étiquettes = 9²⁵ ≈ 7×10²³ séquences. Comme le score
est une somme de morceaux locaux, la programmation dynamique garde pour chaque position et chaque étiquette le
meilleur chemin qui y mène : environ 25 × 9 × 9 ≈ 2 000 opérations. D'où plus de 1 000 phrases par seconde.

**Apprentissage.** On maximise la probabilité des bonnes réponses, moins une pénalité :
$\max_w \sum \log P(y_{vrai} \mid x) - c_1\sum|w_k| - c_2\sum w_k^2$.
Le gradient d'une caractéristique = (nombre de fois où elle apparaît dans les bonnes réponses) − (nombre de fois
où le modèle s'attend à la voir), calculé par l'algorithme forward-backward. L-BFGS suit ce gradient (les
lignes `Loss` et `Error norm` pendant l'entraînement).
- **L1 (`c1`)** met à zéro les poids inutiles : 146 254 caractéristiques actives sur 433 682.
- **L2 (`c2`)** empêche les poids de devenir énormes : protection contre le surapprentissage.

**Pourquoi « conditionnel » et « champ aléatoire ».** Il modélise $P(y \mid x)$ et non la phrase elle-même :
il peut donc utiliser n'importe quelle caractéristique de toute la phrase (contrairement au HMM, qui modélise
$P(x, y)$ et ne regarde que le mot courant). « Champ aléatoire » : les étiquettes sont des variables reliées en
graphe ; « linéaire » : en chaîne.

**CRF contre BiLSTM**

| | CRF | BiLSTM |
|---|---|---|
| Ce qu'il voit d'un mot | les caractéristiques choisies par nous | une représentation apprise |
| Contexte | fenêtre fixe (±2 mots) | toute la phrase, dans les deux sens |
| Nature | linéaire | réseau de neurones |
| Cohérence BIO | garantie (transitions) | non garantie (softmax token par token) |

Perspective à citer : **BiLSTM-CRF** (Lample et al., 2016), qui combine les deux.

**Phrase pour l'oral :** « Le CRF attribue un score à chaque suite d'étiquettes possible, en combinant des
poids liés aux caractéristiques des mots et des poids de transition entre étiquettes voisines. La meilleure
suite est trouvée par l'algorithme de Viterbi, et les poids sont appris en maximisant la probabilité des bonnes
annotations, avec une régularisation L1 et L2. »

### Les choix d'implémentation
- **Caractéristiques** (`crf/caracteristiques.py`) : mot en minuscules, préfixes et suffixes (2 et 3), forme
  (`Tétouan` → `Xx`), casse, chiffres, trait d'union, apostrophe, position, voisins à distance 1 et 2.
- **Aucune caractéristique de langue** : l'application ne connaît pas la langue du texte à l'avance.
- **Incident de mémoire** : 3 entraînements en parallèle avec des bigrammes ont saturé les 8 Go de RAM. L-BFGS
  garde plusieurs copies d'un vecteur de taille « caractéristiques × 9 ». Correction : bigrammes retirés,
  `minfreq = 2`, un entraînement à la fois (environ 20 min chacun).

### Résultats
| c2 (validation) | 0,01 | **0,1** | 1,0 |
|---|---|---|---|
| F1 micro | 0,860 | **0,867** | 0,857 |

La courbe monte puis redescend : trop peu de régularisation = surapprentissage, trop = sous-apprentissage.
`c2 = 0,1` choisi **sur la validation uniquement**.

| Test | Précision | Rappel | F1 micro | F1 macro | Rappel PER |
|---|---|---|---|---|---|
| Total | 0,871 | 0,866 | **0,869** | 0,855 | 0,912 |
| Français | 0,905 | 0,908 | 0,906 | 0,882 | 0,948 |
| Anglais | 0,831 | 0,820 | 0,825 | 0,822 | 0,869 |

Par type (test) : PER 0,91, LOC 0,89, ORG 0,83, MISC 0,78.

**Lecture**
- Validation 0,867 ≈ test 0,869 : le choix de `c2` n'a pas surajusté la validation, le score est fiable.
- F1 macro < F1 micro : le macro donne à MISC (le plus faible) autant de poids qu'à LOC.
- Relancer le test sur le **même** modèle n'est pas tricher (mêmes chiffres) ; ce qui est interdit, c'est de
  changer un réglage après avoir vu le test.

### Analyse d'erreurs par langue
Six catégories (`analyse/erreurs_par_langue.py`) : correct, **oubli** (fuite, la plus grave pour le masquage),
fausse détection (masquage inutile), erreur de type (souvent masquée quand même), délimitation et type + limites
(masquage partiel).

| Test | Correct | Oubli | Erreur de type | Délimitation | Type + limites | Fausses détections |
|---|---|---|---|---|---|---|
| Anglais | 82,0 % | 3,7 % | **10,6 %** | 2,4 % | 1,3 % | 465 |
| Français | 90,8 % | 1,5 % | 4,2 % | 2,3 % | 1,3 % | 498 |

L'écart entre langues vient des **erreurs de type**, pas des oublis. En anglais, beaucoup d'entités sont prises
pour des lieux (PER→LOC 295, MISC→LOC 290, ORG→LOC 244). Causes probables : MISC plus large en anglais ; en
anglais, mois et titres prennent une majuscule, donc la casse informe moins.

**Ce que le modèle a appris** (`resultats/crf/c2_0.1_inspection.md`) :
- `B-PER → I-PER` +11,17 (la plus favorisée), `I-LOC → B-PER` −3,78 ; 35 transitions actives sur 81 ;
- `mot=descartes` → B-PER +6,04 : des noms mémorisés ;
- `mot=captain`, `mot=president` → O +6,6 ; `mot=january` → O +5,8 : la majuscule ne suffit pas ;
- `2:mot=galles` → B-PER +5,2 : « Charles , prince de Galles », le contexte reconnaît une personne.

**Bruit d'annotation.** Dans « le Premier ministre Jacques Chirac », la référence annote *Premier* comme PER.
Les scores sont donc légèrement sous-estimés, de la même façon pour tous les modèles.

### Pourquoi des scripts et pas des notebooks (question posée)
Règle suivie : **un notebook pour explorer et montrer, un script pour le code réutilisé.**
- un module s'**importe** (`from discreta.donnees import charger_partition`), pas un notebook ;
- un notebook a un **état caché** (cellules exécutées dans le désordre) : mauvais pour la reproductibilité ;
- un `.ipynb` est un gros JSON : diffs illisibles et conflits pénibles dans Git ;
- un entraînement de 20 min tourne mieux en script, en arrière-plan ;
- `pytest`, Docker et l'API utilisent des `.py`.

Solution retenue : les deux. Le code dans les modules, et des **notebooks de présentation** qui importent ces
modules et lisent les résultats : `02_baseline_crf.ipynb` (figures du rapport, lecture commentée, exemples
d'erreurs) et `03_jeu_marocain.ipynb`. Ils n'entraînent rien et sont commités avec leurs sorties pour être
lisibles sur GitHub.

### Vérification
```powershell
python crf/entrainer_crf.py --nom essai --sous-ensemble 2000 --max-iter 50   # F1 ≈ 0,72 (4 000 phrases)
python crf/entrainer_crf.py --nom c2_0.1 --c1 0.1 --c2 0.1                   # environ 20 min
python crf/entrainer_crf.py --nom c2_0.1 --evaluer-seulement --test          # 0,867 val, 0,869 test
python analyse/erreurs_par_langue.py resultats/crf/c2_0.1_test_predictions.jsonl
python crf/inspecter_crf.py c2_0.1
```

### Faut-il y revenir ?
Le modèle CRF est figé. J'y reviens pour l'**analyse d'erreurs des BiLSTM** (27-28/12), le **contrôle croisé**
avec le module seqeval d'Oumaima (il doit redonner 0,869) et le **tableau final**.

---

## 3. Étape 3 : le jeu complémentaire marocain

### Pourquoi
Le test WikiNEuRal ressemble à l'entraînement. L'application traitera des courriels, CV et rapports avec des
noms marocains. Le jeu mesure les trois biais vus à l'étape 1 : aucune phrase sans entité, peu de noms marocains,
style encyclopédique. Il sert **uniquement à l'évaluation**.

### Construction
- `maroc_source.jsonl` : 70 phrases fictives (35 FR et leurs 35 équivalents EN), 103 entités (36 PER, 34 LOC,
  32 ORG, 1 MISC), **28 phrases sans entité**, et un champ `pii` (téléphones, e-mails, CIN, mot de passe) pour
  évaluer les expressions régulières.
- Les entités sont écrites **en texte**, dans l'ordre d'apparition (plus facile à relire que des colonnes BIO).
- Conventions de WikiNEuRal respectées : « Moroccan » MISC en anglais, « marocains » `O` en français, titres
  (« M. », « Dr. ») hors entité.
- `scripts/construire_jeu_maroc.py` découpe en tokens, localise chaque entité, vérifie les limites et produit
  `maroc_fr.conllu`, `maroc_en.conllu` et `maroc_positions.jsonl` (positions en caractères).

### L'exercice de vérification (fait le 22/12)
J'ai ajouté une phrase dont l'entité est mal recopiée :
```json
{"id": "test01", "langue": "fr", "texte": "Salma Idrissi travaille chez Atlas Conseil à Tétouan.", "entites": [["Salma Idrissi", "PER"], ["Atlas Consiel", "ORG"], ["Tétouan", "LOC"]], "pii": []}
```
Résultat :
```
ValueError: test01 : « Atlas Consiel » introuvable après la position 13
```

**Pourquoi le script cherche.** L'entité est écrite en texte ; pour mettre B et I sur les bons mots, le script
doit savoir **où** elle est. Il la cherche dans la phrase, comme Ctrl+F.

**Pourquoi la position 13.** Les caractères sont comptés à partir de 0, espaces compris :
```
S  a  l  m  a     I  d  r  i  s  s  i     t ...
0  1  2  3  4  5  6  7  8  9  10 11 12 13 14
```
« Salma Idrissi » occupe 0 à 12 et finit juste avant 13. Les entités étant dans l'ordre, la suivante est
forcément après : la recherche reprend à 13. « Atlas Consiel » n'existe pas (le texte dit « Conseil ») : arrêt.

**Pourquoi c'est utile.** Sans cette vérification, « Atlas Conseil » serait étiqueté `O` et on reprocherait au
modèle d'avoir trouvé une organisation. Le script s'arrête **avant d'écrire les fichiers** : rien n'est abîmé.

Deux autres erreurs détectées :
- `"Atlas Cons"` → `ne tombe pas sur des limites de tokens (Atlas)` : une entité ne peut pas couper un mot ;
- entités dans le désordre → `introuvable`.

### L'expression régulière de découpage (`MOTIF`, ligne 20 du script)
```python
MOTIF = re.compile(r"(?i:\b(?:jusqu|lorsqu|puisqu|qu|[cdjlmnst])['’](?=\w))|['’]s\b|\w+(?:-\w+)*|[^\w\s]")
```
| Morceau | Reconnaît | Exemple |
|---|---|---|
| `(?i:\b(?:jusqu\|…\|[cdjlmnst])['’](?=\w))` | élisions françaises | `l'ENSA` → `l'` + `ENSA` |
| `['’]s\b` | possessif anglais | `Berrada's` → `Berrada` + `'s` |
| `\w+(?:-\w+)*` | mot, avec traits d'union | `Pouvez-vous` |
| `[^\w\s]` | tout autre signe | `.`, `@`, `+` |

`(?i:…)` ignore la casse ; `\b` exige le début d'un mot (pas d'élision dans `aujourd'hui`) ; `(?=\w)` vérifie
qu'un mot suit sans le consommer. Un e-mail est découpé en morceaux : ce n'est pas grave, les expressions
régulières travaillent sur le **texte brut**, d'où les positions en caractères dans `pii`.

Les autres expressions régulières du projet : `forme_simple` (`discreta/donnees.py`, quasi-doublons) et
`forme` (`crf/caracteristiques.py`, `Tétouan` → `Xx`). **Celles des e-mails et téléphones n'existent pas
encore** : c'est la tâche d'Aya.

### Résultats du CRF
| | Test WikiNEuRal | Jeu marocain |
|---|---|---|
| F1 micro | 0,869 | 0,780 |
| Rappel PER | 0,912 | 0,972 |
| Rappel ORG | 0,809 | **0,406** |
| Entités oubliées | 2,5 % (1 052 sur 41 846) | **0 sur 103** |
| Phrases sans entité touchées | non mesurable | 2 sur 28 |

- **Aucun oubli** : le résultat le plus important pour le masquage.
- Organisations inconnues prises pour des personnes (Atlas Conseil, Rif Logistique, Maroc Telecom, Nador
  Textiles, Détroit Services).
- Limites trop larges (« Clinique Al Amal d'El Jadida », « ENSA de Tétouan ») et une trop courte :
  « Office national des aéroports » → « Office ». Dans l'application, « national des aéroports » resterait
  visible : **masquage partiel**, plus gênant qu'une erreur de type.
- Les 2 fausses détections portent sur la CIN « AB123456 », que les expressions régulières traiteront.
- **Limite** : 103 entités, une erreur ≈ 1 point de F1. Ce sont des **tendances**.

### Faut-il y revenir ? Oui
1. **Relecture par Aya et Oumaima** (la fiche dit « annoté et relu par l'équipe ») : dernière occasion de
   modifier le jeu avant l'évaluation des BiLSTM.
2. Évaluation des BiLSTM : fastText reconnaît-il mieux « Atlas Conseil » ?
3. Référence pour évaluer les expressions régulières d'Aya (champ `pii`).

---

## 4. Étape 4 (partie 1) : Docker, robustesse, Render, README

### Pourquoi
- **Docker** : l'image contient Python, les dépendances à versions fixées, le code et les poids, et se lance
  pareil partout (encadrant, Render, soutenance).
- **Robustesse** : un utilisateur enverra des textes vides, des fichiers illisibles, des émojis. L'API doit
  répondre proprement, sans tronquer ni journaliser.
- **Render** : une adresse publique pour tester sans rien installer.

### Les fichiers
- **`Dockerfile`** : `python:3.11-slim` ; dépendances installées **avant** de copier le code (cache Docker :
  modifier le code ne réinstalle pas torch) ; utilisateur non root ; contrôle de santé sur `/health` ; port lu
  dans la variable `PORT` (imposée par Render, 8000 en local).
- **`.dockerignore`** : corpus, `.venv`, notebooks, résultats et modèles CRF exclus de l'image.
- **`docker-compose.yml`** : `docker compose up`, une seule commande comme le promet la fiche.
- **`render.yaml`** : service web Docker, plan gratuit, redéploiement à chaque mise à jour de `main`.
- **`docs/contrat_api.md`** : accord avec Oumaima (routes, format `debut`/`fin`/`type`/`texte`/`source`, codes
  d'erreur, confidentialité, attention aux positions des émojis entre Python et JavaScript).
- **`tests/test_robustesse_api.py`** : 27 tests (vides, trop long, JSON invalide, fichiers Latin-1 et binaires,
  accents, émojis, arabe, espaces invisibles, positions exactes, e-mails et téléphones, nom traceur
  « Secretcanari » absent des journaux). Ignorés tant que `app.py` n'existe pas.

### Vérification possible dès maintenant
```powershell
$env:PYTHONPATH = "C:\Users\PC\AppData\Local\Temp\claude\s\343409502249\scratchpad\stub"
python -m pytest tests/test_robustesse_api.py -v     # 27 réussis contre une API factice
Remove-Item Env:PYTHONPATH
```
Le dossier `scratchpad` est temporaire et peut être effacé : la fausse API peut être recréée à partir du
contrat si besoin.

### Expressions régulières et mots de passe (discussion)
- Proposition pour Aya : `discreta/regles.py`, fonction `detecter_regles(texte)` au format du contrat, évaluée
  sur le champ `pii` du jeu marocain.
- Formes connues : e-mail ; téléphone marocain (`+212` ou `0`, puis 5/6/7, puis 8 chiffres) ; CIN (1-2 lettres
  + 5-6 chiffres, avec un mot-clé de contexte) ; IBAN `MA` + 26 chiffres ; carte bancaire (13-19 chiffres
  **+ algorithme de Luhn**).
- Mots de passe : pas de forme fixe. Approche recommandée : **par le contexte** (mot-clé puis valeur, on masque
  seulement la valeur), par exemple
  `(?i)(?:mot de passe|mdp|password|pwd)\D{0,25}?(?:[:=]|\best\b|\bis\b)\s*(\S+)`, puis retirer la ponctuation
  finale. La détection de « mots bizarres » (entropie) ne vaudrait que comme suggestion à vérifier.
- **Décision à prendre avec Aya** : la fiche ne prévoit que e-mails et téléphones ; CIN et mots de passe sont
  une extension.

---

## 5. Notions pratiques rencontrées

- **Avertissements « LF will be replaced by CRLF »** : sans danger. Git stocke les fins de ligne `LF` et redonne
  `CRLF` sous Windows. `indices_train.json` tient sur une ligne : son empreinte reste identique partout.
- **Fusion de `main` dans ma branche** (étape 4) : bonne direction. Conflit sur le README résolu en gardant ma
  version ; la modification d'Aya (`c7ee6af`, README en anglais, nom « NLP-Document-Anonymization ») a été
  écartée. Langue et nom du projet à décider ensemble.
- **Après une fusion sur GitHub** : `git checkout main` puis `git pull` pour mettre à jour `main` en local.
- **Ajouter des fichiers précis** plutôt que tout un dossier (`git add` ciblé, `git restore --staged` pour
  retirer), pour que chaque commit ne contienne qu'une étape.

---

## 6. Ce qu'il me reste à faire

### Tout de suite
- [ ] Ouvrir la PR de l'étape 4 et envoyer les messages à Aya et Oumaima.
- [ ] `git checkout main`, `git pull` (main local en retard).
- [ ] Décider avec Aya : CIN et mots de passe dans les expressions régulières ?
- [ ] Décider en équipe : langue du README (français ou anglais) et nom du projet (Discreta ou
  NLP-Document-Anonymization).

### Quand l'équipe aura avancé
| Quand | Quoi | Dépend de |
|---|---|---|
| dès que possible | Relecture du jeu marocain par Aya et Oumaima ; si modification : reconstruire et réévaluer le CRF | Aya, Oumaima |
| dès que `app.py` existe | `python -m pytest tests/test_robustesse_api.py -v` ; corriger le contrat si besoin ; noter les résultats dans `rapport/03_deploiement.md` | Oumaima (API) |
| 25-26/12 | Lancer Docker Desktop ; `docker compose up --build` depuis le dépôt ; vérifier `/health` et `docker ps` (healthy) | API + poids du BiLSTM et vocabulaire dans `modeles/` (Aya) |
| 25-26/12 | Aligner `torch` dans `requirements.txt` sur la version d'Aya | Aya |
| 27-28/12 | Render : New → Blueprint → dépôt ; vérifier la mémoire (512 Mo) ; adresse publique dans le README | fusion dans `main` |
| 27-28/12 | Analyse d'erreurs par langue des BiLSTM (`analyse/erreurs_par_langue.py`), sur val, test et jeu marocain | prédictions JSONL `{"langue", "tokens", "tags", "pred"}` |
| 27-28/12 | Contrôle croisé : le module seqeval d'Oumaima doit redonner 0,869 pour le CRF | Oumaima |
| 28/12 | README : scores des BiLSTM, adresse Render | tableau final d'Oumaima |
| 27-28/12 | Rédaction : compléter `rapport/01` à `04` (résultats des tests, comparaison CRF/BiLSTM) | |
| 29-30/12 | Relecture et vérification du rapport (cohérence des chiffres avec `resultats/`) | |

### Questions probables à la soutenance (à préparer)
- Pourquoi le F1 par entité et pas l'accuracy ? (87,7 % de `O`)
- Pourquoi retirer les quasi-doublons ? (fuite vers val/test, exemple Metacritic)
- Comment fonctionne le CRF ? Qu'est-ce que Viterbi ? À quoi servent L1 et L2 ?
- Pourquoi le test ne sert qu'une fois ? (validation 0,867 ≈ test 0,869)
- Pourquoi le CRF est-il moins bon en anglais ? (erreurs de type, MISC, majuscules)
- Pourquoi un oubli est-il plus grave qu'une erreur de type pour le masquage ?
- Que montre le jeu marocain ? Pourquoi ses chiffres sont-ils des tendances ? (103 entités)
- Comment l'application gère-t-elle un texte trop long ou un fichier illisible ? (contrat, tests)
- Pourquoi Docker ? Pourquoi un utilisateur non root ? Pourquoi lire le port dans `PORT` ?

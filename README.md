# Discreta

**Détection et masquage assisté des informations personnelles dans des textes français et anglais.**

Projet de fin de module Deep Learning / NLP, ENSA Tétouan, GI3, 2026–2027.
Réalisé par MOHITO Raihana, RAISSOUNI Aya et ZERBOUHI Oumaima, encadré par Pr. Yacine EL YOUNOUSSI.

Avant de partager un document (CV, courriel, rapport), il faut masquer ce qui identifie des personnes.
Discreta repère automatiquement les **personnes, organisations et lieux** (reconnaissance d'entités nommées
par un BiLSTM bilingue) ainsi que les **e-mails et téléphones** (expressions régulières), puis laisse
l'utilisateur corriger les détections et choisir ce qu'il masque. L'outil **assiste** la relecture humaine,
il ne la remplace pas.

---

## Lancer l'application

### Avec Docker (recommandé)
```bash
docker compose up
```
puis ouvrir <http://localhost:8000>.

### Sans Docker
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (Linux / macOS : source .venv/bin/activate)
pip install -r requirements.txt
uvicorn app:app
```

### En ligne
Version publique déployée sur Render : _adresse à ajouter après le déploiement_.
Sur le plan gratuit, le service s'endort après 15 minutes sans visite : la première requête peut prendre
une minute.

---

## Structure du dépôt

```
app.py                       API FastAPI (/health, /api/detecter, /api/detecter-fichier) et page web
static/                      page web (relecture, correction, masquage, export TXT), logo
discreta/donnees.py          chargement WikiNEuRal, corrections, partitions fixes (utilisé par toute l'équipe)
discreta/tokenizer.py        découpage en tokens avec positions ; masquage.py : masquage par positions
discreta/regles.py           expressions régulières (e-mails, téléphones), via discreta/detection/
discreta/data, models, training, inference.py   vocabulaire, BiLSTM, entraînement, prédiction
modeles/bilstm/              poids, configuration et vocabulaire du BiLSTM déployé
data/indices_train.json      les 100 000 phrases d'entraînement communes (graine 42)
data/complementaire/         jeu fictif du contexte marocain (FR/EN) : test de généralisation
notebooks/                   analyse exploratoire, résultats du CRF, jeu marocain, entraînement du BiLSTM (Colab)
crf/                         baseline CRF (caractéristiques + entraînement)
analyse/                     scores seqeval par langue, analyse d'erreurs (pour tout modèle)
resultats/crf, resultats/bilstm   scores, analyses d'erreurs, courbes d'apprentissage
rapport/                     rédaction et figures
tests/                       tests unitaires, données, jeu marocain, robustesse de l'API
docs/contrat_api.md          routes, formats et messages d'erreur de l'API
Dockerfile, docker-compose.yml, render.yaml   conteneurisation et déploiement
```

---

## Données

[WikiNEuRal](https://github.com/Babelscape/wikineural) (Tedeschi et al., *Findings of EMNLP 2021*),
parties française et anglaise : 241 985 phrases de Wikipédia annotées automatiquement en BIO, avec
4 types d'entités (PER, LOC, ORG, MISC), soit 9 étiquettes. Licence **CC BY-NC-SA 4.0** : usage de
recherche non commercial. Le corpus n'est pas versionné ; il est téléchargé au premier usage.

| Partition | Français | Anglais | Total | Origine |
|---|---|---|---|---|
| Entraînement | 50 000 | 50 000 | 100 000 | tirage avec graine fixe parmi 193 247 phrases (273 quasi-doublons de val/test retirés) |
| Validation | 12 600 | 11 590 | 24 190 | partition des auteurs, complète : choix des réglages |
| Test | 12 678 | 11 597 | 24 275 | partition des auteurs, complète : utilisée une seule fois, à la fin |
| Jeu marocain | 35 | 35 | 70 | phrases fictives, dont 28 sans entité : généralisation |

Corrections appliquées au chargement, identiques pour tous les modèles :
- les 5 640 étiquettes `I-X` isolées deviennent `B-X` (IOB2 valide) ;
- l'apostrophe courbe `’` devient droite `'`. Un caractère remplace un caractère, donc les positions dans le texte ne bougent pas.

Recréer les partitions et le jeu marocain :
```bash
pip install -r requirements-dev.txt
python scripts/creer_partitions.py
python scripts/construire_jeu_maroc.py
```

---

## Modèles et résultats

Évaluation par entité complète avec **seqeval en mode strict (IOB2)** : une entité est juste si ses
limites et son type sont exacts. L'accuracy par token n'est pas utilisée : 87,7 % des tokens sont `O`.

| Modèle | Partition | Précision | Rappel | F1 micro | F1 macro | Rappel PER |
|---|---|---|---|---|---|---|
| CRF (baseline, c1 = 0,1, c2 = 0,1) | validation | 0,870 | 0,865 | 0,867 | 0,850 | 0,910 |
| CRF (baseline) | **test** | 0,871 | 0,866 | **0,869** | 0,855 | 0,912 |
| CRF (baseline) | jeu marocain | 0,784 | 0,777 | 0,780 | 0,692 | 0,972 |
| BiLSTM, dropout 0,3 | validation | 0,844 | 0,799 | 0,821 | 0,805 | 0,810 |
| BiLSTM, dropout 0,5 | validation | 0,844 | 0,803 | 0,823 | 0,805 | 0,827 |
| BiLSTM, dropout 0,5 | **test** | 0,853 | 0,814 | **0,833** | 0,817 | 0,832 |
| BiLSTM, dropout 0,5 | jeu marocain | 0,436 | 0,398 | 0,416 | 0,313 | 0,222 |
| BiLSTM + fastText | validation | | | | | |

Reproduire la baseline CRF :
```bash
python crf/entrainer_crf.py --nom c2_0.1 --c1 0.1 --c2 0.1      # entraînement + validation
python crf/entrainer_crf.py --nom c2_0.1 --evaluer-seulement --test    # test final, une seule fois
python crf/entrainer_crf.py --nom c2_0.1 --evaluer-seulement --maroc   # jeu marocain
python analyse/erreurs_par_langue.py resultats/crf/c2_0.1_val_predictions.jsonl
```

Réévaluer le BiLSTM déployé (vérifie le corpus, reproduit le F1 de validation, écrit les prédictions) puis
analyser ses erreurs :
```bash
python -m discreta.training.evaluate
python analyse/erreurs_par_langue.py resultats/bilstm/random_d05_test_predictions.jsonl
```

**Ce que montre l'analyse d'erreurs** (`rapport/05_analyse_erreurs_langue.md`). Le BiLSTM fait moins d'erreurs
de type que le CRF, mais oublie trois fois plus d'entités (test : 5,6 % contre 1,5 % en français, 11,2 % contre
3,7 % en anglais). Sur le jeu marocain, le CRF n'oublie aucune entité, le BiLSTM en oublie 23 sur 103 : les noms
absents de son vocabulaire reçoivent un vecteur commun qui ne garde ni la casse ni les affixes.

---

## Tests

```bash
python -m pytest -v
```
- `tests/test_donnees.py` : corrections BIO, absence de fuite entre l'entraînement et val/test ;
- `tests/test_jeu_maroc.py` : étiquettes valides et positions exactes du jeu marocain ;
- `tests/test_robustesse_api.py` : 27 tests sur l'API (texte vide ou trop long, fichier illisible, accents,
  émojis, écriture arabe, positions exactes, absence de journalisation du texte) ;
- les autres fichiers testent le tokenizer, le masquage, les règles, le vocabulaire, le BiLSTM et l'entraînement.

État au 30/12/2026 : 699 tests réussis, 1 ignoré (il exige un GPU). L'image Docker se construit et passe son
contrôle de santé ; le service occupe environ 280 Mo une fois le modèle chargé.

---

## Limites

- Les annotations de WikiNEuRal sont automatiques, donc imparfaites.
- Le corpus ne contient aucune phrase sans entité : le modèle peut produire des fausses détections sur des textes ordinaires.
- Les noms marocains sont peu représentés (« Maroc » apparaît dans 215 phrases françaises, « France » dans 2 683).
- Le BiLSTM déployé reconnaît mal les noms absents de son vocabulaire, en particulier les noms marocains
  (rappel PER de 0,22 sur le jeu marocain) : des noms de personnes peuvent rester visibles.
- Les règles ne couvrent que les e-mails et les téléphones : numéros de CIN, mots de passe et identifiants
  sans forme fixe ne sont pas détectés.
- **Une relecture humaine reste indispensable avant tout partage.**

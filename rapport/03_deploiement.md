# Déploiement

## Architecture

Le modèle est exposé par une API REST FastAPI, qui sert aussi la page web. La page envoie le texte saisi
ou le contenu d'un fichier TXT à la route `POST /api/detecter`. L'API renvoie, pour chaque détection, son
type, sa source (modèle ou règle) et ses positions `[début, fin)` dans le texte original. La page
surligne les détections, permet de les corriger, puis exporte la copie masquée. Les formats, les routes
et les messages d'erreur sont fixés dans `docs/contrat_api.md`.

## Conteneurisation

L'application est empaquetée avec Docker. L'image part de `python:3.11-slim` et contient les dépendances
à versions fixées (`requirements.txt`, avec torch 2.14.1 en version CPU, la version utilisée pour
l'entraînement du BiLSTM), le code, la page web et les poids du BiLSTM (`modeles/bilstm/`). Trois choix
structurent le `Dockerfile` :
- les dépendances sont installées **avant** la copie du code : modifier le code ne relance pas
  l'installation, qui reste en cache ;
- un fichier `.dockerignore` exclut le corpus, les expériences et les modèles CRF. L'image ne contient
  que ce qui sert en production ;
- l'application tourne sous un utilisateur non privilégié, et un contrôle de santé interroge `/health`.
  Le démarrage prend environ 80 secondes lors d'un premier lancement (35 s pour importer torch, 40 s pour
  charger le modèle) : le contrôle de santé accorde un délai de grâce de 120 secondes. Avec le délai initial
  de 30 secondes, Docker déclarait à tort le conteneur défaillant pendant le chargement.

Le lancement local tient en une commande, `docker compose up`. Le lancement direct `uvicorn app:app`
reste possible.

## Hébergement

Le service est prévu pour Render (service web, plan gratuit) à partir du même `Dockerfile`, décrit dans
`render.yaml`. Render impose son port par la variable d'environnement `PORT`, que la commande de
démarrage lit (8000 par défaut en local). Chaque mise à jour de la branche `main` déclenche un nouveau
déploiement. Sur le plan gratuit, le service s'endort après 15 minutes d'inactivité et dispose de 512 Mo de
mémoire. Mesuré dans le conteneur, le service occupe environ 280 Mo une fois le modèle chargé : il tient
dans cette limite. Après une mise en veille, la première requête attend le redémarrage (environ une minute).

## Tests de robustesse

`tests/test_robustesse_api.py` vérifie le comportement de l'API face aux entrées qu'un utilisateur peut
envoyer :

| Catégorie | Cas testés | Comportement attendu |
|---|---|---|
| Entrées vides | texte vide, espaces seuls, fichier vide | refus avec un message clair |
| Taille | texte au-delà de la limite ; texte exactement à la limite | refus 413 sans troncature ; acceptation |
| Format | JSON invalide, champ absent, fichier Latin-1, fichier binaire | refus 400 / 422 avec message |
| Caractères | accents, apostrophes courbes, émojis, écriture arabe, tabulations, espaces insécables, caractères invisibles, casse | texte conservé ; pour chaque détection, `texte[début:fin]` égal au texte détecté |
| Règles | e-mail, téléphone au format international et national | détection avec les bonnes positions |
| Confidentialité | phrase contenant un nom traceur | le nom n'apparaît ni dans les journaux ni sur la sortie standard |

Le cas des émojis met en évidence un risque de décalage entre l'API et la page web : Python compte les
positions en caractères Unicode, JavaScript en unités UTF-16. La page doit convertir les positions
reçues.

## Résultats

**Tests automatiques.** Les 27 tests de robustesse passent sur l'API finale (`app.py`), ainsi que l'ensemble des
tests du dépôt (699 réussis ; un seul test ignoré, qui exige un GPU).

**Image Docker.** Construite depuis le dépôt avec `docker compose up --build` :

| Mesure | Valeur |
|---|---|
| Taille de l'image | 1,6 Go (dont torch CPU) |
| Mémoire du service, modèle chargé | environ 280 Mo |
| Démarrage, premier lancement | environ 80 s |
| Analyse d'un texte de 19 200 caractères | 0,2 s |

Vérifications faites en HTTP sur le conteneur : page web et logo servis (200), détection avec des positions
exactes (`texte[début:fin]` égal au texte détecté), fichier TXT accepté, texte vide refusé (422), texte de
20 001 caractères refusé sans troncature (413), règle e-mail appliquée, et aucun texte soumis dans les journaux
du conteneur (nom traceur absent).

**Ce que les tests ne mesurent pas.** Ils vérifient que l'API répond correctement, pas ce qu'elle détecte. Sur
la phrase de la fiche, « Salma Idrissi travaille chez Atlas Conseil à Tétouan », le BiLSTM déployé détecte
« Salma » sans « Idrissi » et classe « Tétouan » comme organisation ; dans « Merci de contacter Khadija Alaoui »,
le nom n'est pas détecté. Les noms connus de Wikipédia (« Emmanuel Macron », « Angela Merkel ») sont, eux,
bien reconnus. Ce comportement correspond à l'analyse d'erreurs (`rapport/05_analyse_erreurs_langue.md`) et
confirme que la relecture humaine reste indispensable. Les règles ne couvrent que les e-mails et les
téléphones, comme prévu : les numéros de CIN et les mots de passe ne sont pas détectés.

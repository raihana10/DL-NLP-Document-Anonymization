# Déploiement

## Architecture

Le modèle est exposé par une API REST FastAPI, qui sert aussi la page web. La page envoie le texte saisi
ou le contenu d'un fichier TXT à la route `POST /api/detecter`. L'API renvoie, pour chaque détection, son
type, sa source (modèle ou règle) et ses positions `[début, fin)` dans le texte original. La page
surligne les détections, permet de les corriger, puis exporte la copie masquée. Les formats, les routes
et les messages d'erreur sont fixés dans `docs/contrat_api.md`.

## Conteneurisation

L'application est empaquetée avec Docker. L'image part de `python:3.11-slim` et contient les dépendances
à versions fixées (`requirements.txt`, avec torch en version CPU pour garder l'image légère), le code et
les poids du BiLSTM. Trois choix structurent le `Dockerfile` :
- les dépendances sont installées **avant** la copie du code : modifier le code ne relance pas
  l'installation, qui reste en cache ;
- un fichier `.dockerignore` exclut le corpus, les expériences et les modèles CRF. L'image ne contient
  que ce qui sert en production ;
- l'application tourne sous un utilisateur non privilégié, et un contrôle de santé interroge `/health`.

Le lancement local tient en une commande, `docker compose up`. Le lancement direct `uvicorn app:app`
reste possible.

## Hébergement

Le service est déployé sur Render (service web, plan gratuit) à partir du même `Dockerfile`, décrit dans
`render.yaml`. Render impose son port par la variable d'environnement `PORT`, que la commande de
démarrage lit (8000 par défaut en local). Chaque mise à jour de la branche `main` déclenche un nouveau
déploiement. Sur le plan gratuit, le service s'endort après 15 minutes d'inactivité et dispose de 512 Mo de
mémoire, ce qui suffit pour un BiLSTM en inférence sur CPU.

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

_Résultats des tests sur l'API finale : à compléter._

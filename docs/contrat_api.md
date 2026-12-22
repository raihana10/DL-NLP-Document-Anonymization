# Contrat de l'API Discreta (proposition à valider en équipe)

Ce document fixe ce que l'API doit accepter et renvoyer. Les tests de robustesse
(`tests/test_robustesse_api.py`), le Dockerfile et `render.yaml` reposent dessus.
Si l'équipe choisit d'autres noms, il suffit de les changer ici et dans les tests.

## Fichiers attendus

| Élément | Emplacement | Responsable |
|---|---|---|
| Application FastAPI | `app.py`, objet `app` (lancement : `uvicorn app:app`) | Oumaima |
| Page web | servie par la même application | Oumaima |
| Poids du BiLSTM **et vocabulaire** | dossier `modeles/` (seul dossier de données copié dans l'image) | Aya |
| Longueur maximale | constante `LONGUEUR_MAX` dans `app.py` (proposition : 20 000 caractères) | Oumaima |

## Routes

### `GET /health`
Réponse `200` dès que le modèle est chargé. Sert au contrôle de santé de Docker et de Render.

### `POST /api/detecter`
Corps JSON : `{"texte": "Salma Idrissi travaille chez Atlas Conseil à Tétouan."}`

Réponse `200` :
```json
{
  "entites": [
    {"debut": 0,  "fin": 13, "type": "PER", "texte": "Salma Idrissi", "source": "modele"},
    {"debut": 29, "fin": 42, "type": "ORG", "texte": "Atlas Conseil", "source": "modele"},
    {"debut": 45, "fin": 52, "type": "LOC", "texte": "Tétouan",       "source": "modele"}
  ]
}
```
- `debut` / `fin` : positions en caractères dans le texte **tel qu'il a été envoyé** (fin exclue),
  de sorte que `texte[debut:fin] == entite["texte"]`.
- `type` : `PER`, `ORG`, `LOC`, `MISC` (modèle) ou `EMAIL`, `TELEPHONE` (règles).
- `source` : `modele` ou `regle`.

### `POST /api/detecter-fichier`
Formulaire multipart, champ `fichier` : un fichier `.txt` encodé en UTF-8. Même réponse que ci-dessus.

## Erreurs : toujours un message clair, jamais de troncature silencieuse

| Cas | Code | Exemple de `detail` |
|---|---|---|
| Texte vide ou seulement des espaces | 400 ou 422 | « Le texte est vide. » |
| Champ `texte` absent, JSON invalide | 422 | (message FastAPI) |
| Texte plus long que `LONGUEUR_MAX` | 413 | « Texte trop long : 25 000 caractères, maximum 20 000. » |
| Fichier non UTF-8 ou binaire | 400 | « Fichier illisible : encodage UTF-8 attendu. » |
| Fichier qui n'est pas un .txt | 400 ou 415 | « Seuls les fichiers .txt sont acceptés. » |

## Confidentialité
Les textes reçus ne sont **ni journalisés ni stockés** : aucun `print`, aucun `logging` du texte,
aucune écriture sur disque.

## Point d'attention : positions Python et JavaScript
Python compte les positions en caractères Unicode ; JavaScript compte en unités UTF-16.
Un émoji (😀) vaut 1 en Python et 2 en JavaScript : sans précaution, tous les surlignages qui le
suivent seraient décalés d'un caractère. La page web doit convertir les positions
(par exemple avec `Array.from(texte)`) ou l'API doit fournir les deux.

"""Tokenizer avec conservation des positions exactes dans le texte original.

Permet d'aligner les tokens envoyés au modèle (normalisés avec `normaliser_token`)
avec leurs positions `[debut, fin)` en caractères Unicode dans le texte brut,
puis de reconstruire les entités nommées à partir des étiquettes BIO prédites.
"""
import re
from dataclasses import dataclass

from discreta.donnees import normaliser_token, reparer_bio

_MOTIF_TOKEN = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)


@dataclass(frozen=True)
class TokenPosition:
    """Token normalisé accompagné de ses bornes `[debut, fin)` dans le texte original."""

    texte: str
    debut: int
    fin: int


def tokeniser_avec_positions(texte, normaliser=True):
    """Découpe `texte` en `TokenPosition(texte, debut, fin)`.

    Les espaces, tabulations et retours à la ligne sont ignorés comme tokens,
    mais les indices `debut` et `fin` restent exactement ceux du texte original
    (en caractères Unicode).
    """
    if not texte:
        return []
    tokens = []
    for m in _MOTIF_TOKEN.finditer(texte):
        brut = m.group(0)
        tok = normaliser_token(brut) if normaliser else brut
        tokens.append(TokenPosition(texte=tok, debut=m.start(), fin=m.end()))
    return tokens


def extraire_entites_bio(texte, tokens_pos, tags, source="modele", reparer=True):
    """Reconstruit les entités `{"debut", "fin", "type", "texte", "source"}` depuis des tags BIO.

    Paramètres :
    - `texte` : texte original complet ;
    - `tokens_pos` : liste de `TokenPosition` issue de `tokeniser_avec_positions(texte)` ;
    - `tags` : séquence d'étiquettes BIO de même longueur que `tokens_pos` ;
    - `source` : identifiant de source (par défaut `"modele"`) ;
    - `reparer` : applique `reparer_bio` pour convertir les `I-X` isolés en `B-X`.
    """
    if len(tokens_pos) != len(tags):
        raise ValueError(
            f"Longueurs incompatibles : {len(tokens_pos)} tokens contre {len(tags)} étiquettes."
        )
    if not tokens_pos:
        return []

    tags_valides = reparer_bio(tags) if reparer else list(tags)
    entites = []
    debut_entite = None
    fin_entite = None
    type_entite = None

    for tok, tag in zip(tokens_pos, tags_valides):
        if tag.startswith("B-"):
            if type_entite is not None:
                entites.append({
                    "debut": debut_entite,
                    "fin": fin_entite,
                    "type": type_entite,
                    "texte": texte[debut_entite:fin_entite],
                    "source": source,
                })
            debut_entite = tok.debut
            fin_entite = tok.fin
            type_entite = tag[2:]
        elif tag.startswith("I-") and type_entite == tag[2:]:
            fin_entite = tok.fin
        else:
            if type_entite is not None:
                entites.append({
                    "debut": debut_entite,
                    "fin": fin_entite,
                    "type": type_entite,
                    "texte": texte[debut_entite:fin_entite],
                    "source": source,
                })
                debut_entite = None
                fin_entite = None
                type_entite = None

    if type_entite is not None:
        entites.append({
            "debut": debut_entite,
            "fin": fin_entite,
            "type": type_entite,
            "texte": texte[debut_entite:fin_entite],
            "source": source,
        })

    return entites

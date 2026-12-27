"""Masquage par positions dans le texte original et résolution des chevauchements."""

CATEGORIES_MASQUEES_PAR_DEFAUT = frozenset({"PER", "ORG", "LOC", "EMAIL", "TELEPHONE"})


def _valider_entite(entite, longueur_texte):
    debut = entite["debut"]
    fin = entite["fin"]
    if not isinstance(debut, int) or not isinstance(fin, int):
        raise ValueError(f"Bornes invalides (entiers attendus) : {entite}")
    if debut < 0 or fin > longueur_texte or debut >= fin:
        raise ValueError(
            f"Bornes hors limites [{debut}, {fin}) pour un texte de longueur {longueur_texte}."
        )


def resoudre_chevauchements(entites, priorite_source=("regle", "modele")):
    """Trie les entités par `debut` et supprime les chevauchements.

    En cas de chevauchement, on privilégie :
    1. la source la plus prioritaire dans `priorite_source` (ex. `"regle"` avant `"modele"`),
    2. puis l'entité la plus longue,
    3. puis celle qui commence le plus tôt.
    """
    if not entites:
        return []

    rang_source = {s: i for i, s in enumerate(priorite_source)}
    ordonnees = sorted(
        entites,
        key=lambda e: (
            rang_source.get(e.get("source", ""), len(rang_source)),
            -(e["fin"] - e["debut"]),
            e["debut"],
        ),
    )

    retenues = []
    for e in ordonnees:
        if any(e["debut"] < r["fin"] and r["debut"] < e["fin"] for r in retenues):
            continue
        retenues.append(dict(e))

    retenues.sort(key=lambda e: (e["debut"], e["fin"]))
    return retenues


def masquer_texte(
    texte,
    entites,
    categories=None,
    remplacement=None,
):
    """Remplace les entités sélectionnées dans `texte` sans décaler les autres caractères.

    Paramètres :
    - `texte` : chaîne originale ;
    - `entites` : liste de dicts contenant au minimum `debut`, `fin`, `type` ;
    - `categories` : ensemble/liste des types à masquer (par défaut :
      `CATEGORIES_MASQUEES_PAR_DEFAUT`, soit PER, ORG, LOC, EMAIL, TELEPHONE ; MISC exclu) ;
    - `remplacement` : chaîne fixe, dict `{type: balise}`, ou fonction `entite -> str`.
      Par défaut, produit `f"[{entite['type']}]"`.
    """
    if not texte or not entites:
        return texte

    cats = CATEGORIES_MASQUEES_PAR_DEFAUT if categories is None else set(categories)
    if not cats:
        return texte

    longueur = len(texte)
    filtrees = []
    for e in entites:
        _valider_entite(e, longueur)
        if e["type"] in cats:
            filtrees.append(e)

    if not filtrees:
        return texte

    sans_chevauchement = resoudre_chevauchements(filtrees)

    morceaux = []
    curseur = 0
    for e in sans_chevauchement:
        morceaux.append(texte[curseur:e["debut"]])
        if callable(remplacement):
            balise = remplacement(e)
        elif isinstance(remplacement, dict):
            balise = remplacement.get(e["type"], f"[{e['type']}]")
        elif isinstance(remplacement, str):
            balise = remplacement
        else:
            balise = f"[{e['type']}]"
        morceaux.append(balise)
        curseur = e["fin"]
    morceaux.append(texte[curseur:])
    return "".join(morceaux)

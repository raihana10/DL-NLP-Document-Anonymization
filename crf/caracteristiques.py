"""Caractéristiques du CRF : ce que le modèle « voit » de chaque token et de ses voisins.

Un CRF ne lit pas les mots comme un réseau de neurones : on lui décrit chaque token
par une liste de caractéristiques (casse, préfixes, suffixes, forme, mots voisins).
Il apprend un poids pour chaque couple (caractéristique, étiquette), plus un poids
pour chaque transition entre deux étiquettes (par exemple B-PER -> I-PER).
"""
import re


def forme(mot):
    """Forme abrégée du mot : « Tétouan » -> « Xx », « 2026 » -> « d », « A.B » -> « X.X »."""
    f = re.sub(r"[A-ZÀ-Ý]", "X", mot)
    f = re.sub(r"[a-zß-ÿ]", "x", f)
    f = re.sub(r"\d", "d", f)
    return re.sub(r"(.)\1+", r"\1", f)  # répétitions fusionnées


def caracteristiques_token(tokens, i):
    mot = tokens[i]
    bas = mot.lower()
    c = [
        "biais",
        "mot=" + bas,
        "suf3=" + bas[-3:],
        "suf2=" + bas[-2:],
        "pre3=" + bas[:3],
        "pre2=" + bas[:2],
        "forme=" + forme(mot),
        f"long={min(len(mot), 10)}",
    ]
    if mot[:1].isupper():
        c.append("majuscule_initiale")
    if mot.isupper() and len(mot) > 1:
        c.append("tout_majuscule")
    if any(ch.isdigit() for ch in mot):
        c.append("contient_chiffre")
    if "-" in mot:
        c.append("tiret")
    if "'" in mot:
        c.append("apostrophe")
    if i == 0:
        c.append("debut_phrase")
    if i == len(tokens) - 1:
        c.append("fin_phrase")

    # Contexte : les voisins à distance 1 et 2
    for d in (-2, -1, 1, 2):
        j = i + d
        if 0 <= j < len(tokens):
            v = tokens[j]
            c.append(f"{d}:mot=" + v.lower())
            if abs(d) == 1:
                c.append(f"{d}:forme=" + forme(v))
                c.append(f"{d}:suf3=" + v.lower()[-3:])
                if v[:1].isupper():
                    c.append(f"{d}:majuscule_initiale")
        else:
            c.append(f"{d}:hors_phrase")
    # Pas de bigrammes (« new|york ») : ils multiplient le nombre de caractéristiques, donc la mémoire
    # de l'entraînement, alors que le CRF combine déjà le mot et ses voisins grâce aux transitions.
    return c


def caracteristiques_phrase(tokens):
    return [caracteristiques_token(tokens, i) for i in range(len(tokens))]

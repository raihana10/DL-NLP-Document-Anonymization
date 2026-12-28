"""Chargement en streaming d'embeddings fastText (.vec) alignés sur le vocabulaire partagé."""

from pathlib import Path
import torch

from discreta.data.vocabulary import PAD_ID, PAD_TOKEN, UNK_ID, UNK_TOKEN, Vocabulary


def charger_vecteurs_vec(
    chemin: str | Path,
    tokens_cibles: set[str],
    embedding_dim: int,
) -> dict[str, torch.Tensor]:
    """Lit un fichier fastText `.vec` en ne conservant que les mots présents dans `tokens_cibles`."""
    vecteurs: dict[str, torch.Tensor] = {}
    chemin = Path(chemin)
    with chemin.open("r", encoding="utf-8", errors="ignore") as f:
        premiere = f.readline()
        if not premiere:
            return vecteurs
        morceaux = premiere.rstrip().split(" ")
        # L'en-tête standard fastText a 2 entiers : "<nb_mots> <dim>"
        if len(morceaux) == 2 and morceaux[0].isdigit() and morceaux[1].isdigit():
            dim_fichier = int(morceaux[1])
            if dim_fichier != embedding_dim:
                raise ValueError(
                    f"Dimension fastText attendue {embedding_dim}, trouvée {dim_fichier} dans {chemin}"
                )
        else:
            _traiter_ligne_vec(morceaux, tokens_cibles, embedding_dim, vecteurs)

        for ligne in f:
            morceaux = ligne.rstrip().split(" ")
            _traiter_ligne_vec(morceaux, tokens_cibles, embedding_dim, vecteurs)
    return vecteurs


def _traiter_ligne_vec(
    morceaux: list[str],
    tokens_cibles: set[str],
    embedding_dim: int,
    vecteurs: dict[str, torch.Tensor],
) -> None:
    if len(morceaux) != embedding_dim + 1:
        return
    mot = morceaux[0]
    if mot not in tokens_cibles:
        return
    vecteurs[mot] = torch.tensor([float(x) for x in morceaux[1:]], dtype=torch.float32)


def aligner_embeddings_fasttext(
    vocabulary: Vocabulary,
    chemins_vec: list[str | Path],
    embedding_dim: int = 100,
    seed: int = 42,
) -> tuple[torch.Tensor, dict]:
    """Construit une matrice `(len(vocabulary), embedding_dim)` alignée sur `vocabulary`.

    Si plusieurs fichiers `.vec` sont fournis (ex. français et anglais), les vecteurs
    d'un même token sont moyennés. Les tokens absents (OOV) sont initialisés
    aléatoirement (graine fixe) avec l'écart-type des vecteurs trouvés, et `PAD_ID`
    est mis à zéro.
    """
    if not isinstance(vocabulary, Vocabulary):
        raise TypeError("vocabulary doit être une instance de Vocabulary")
    if not chemins_vec:
        raise ValueError("Fournir au moins un fichier .vec fastText")

    cibles = set(vocabulary.id_to_token) | {t.lower() for t in vocabulary.id_to_token}
    cibles.discard(PAD_TOKEN)
    cibles.discard(UNK_TOKEN)

    somme: dict[str, torch.Tensor] = {}
    compte: dict[str, int] = {}
    for chemin in chemins_vec:
        trouves = charger_vecteurs_vec(chemin, cibles, embedding_dim)
        for mot, vec in trouves.items():
            if mot in somme:
                somme[mot] = somme[mot] + vec
                compte[mot] += 1
            else:
                somme[mot] = vec.clone()
                compte[mot] = 1

    vecteurs_moyens = {mot: somme[mot] / compte[mot] for mot in somme}

    gen = torch.Generator().manual_seed(seed)
    if vecteurs_moyens:
        pile = torch.stack(list(vecteurs_moyens.values()))
        std = float(pile.std().clamp_min(1e-4))
    else:
        std = 0.05

    matrice = torch.randn((len(vocabulary), embedding_dim), generator=gen, dtype=torch.float32) * std
    matrice[PAD_ID].zero_()

    exacts = 0
    minuscules = 0
    oov = 0
    for idx, token in enumerate(vocabulary.id_to_token):
        if idx in (PAD_ID, UNK_ID):
            continue
        if token in vecteurs_moyens:
            matrice[idx] = vecteurs_moyens[token]
            exacts += 1
        elif token.lower() in vecteurs_moyens:
            matrice[idx] = vecteurs_moyens[token.lower()]
            minuscules += 1
        else:
            oov += 1

    stats = {
        "vocab_size": len(vocabulary),
        "embedding_dim": embedding_dim,
        "trouves_exact": exacts,
        "trouves_minuscule": minuscules,
        "oov": oov,
        "couverture": round((exacts + minuscules) / max(1, len(vocabulary) - 2), 4),
    }
    return matrice, stats

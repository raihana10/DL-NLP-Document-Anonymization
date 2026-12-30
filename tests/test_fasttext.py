"""Tests unitaires pour le chargement et l'alignement des embeddings fastText."""
import torch
import pytest

from discreta.data.vocabulary import PAD_ID, Vocabulary
from discreta.models.config import BiLSTMConfig
from discreta.models.embeddings import build_embedding
from discreta.models.fasttext import aligner_embeddings_fasttext


def test_aligner_embeddings_fasttext_bilingue(tmp_path):
    vocab = Vocabulary.build([{"split": "train", "lang": "fr", "tokens": ["Salma", "travaille", "à", "Tétouan", "inconnuxyz"]}])

    fr_vec = tmp_path / "fr.vec"
    fr_vec.write_text(
        "3 4\n"
        "Salma 1.0 0.0 0.0 0.0\n"
        "à 0.0 1.0 0.0 0.0\n"
        "tétouan 0.0 0.0 1.0 0.0\n",
        encoding="utf-8",
    )
    en_vec = tmp_path / "en.vec"
    en_vec.write_text(
        "2 4\n"
        "Salma 3.0 0.0 0.0 0.0\n"
        "travaille 0.0 0.0 0.0 2.0\n",
        encoding="utf-8",
    )

    matrice, stats = aligner_embeddings_fasttext(vocab, [fr_vec, en_vec], embedding_dim=4, seed=42)
    assert matrice.shape == (len(vocab), 4)
    assert torch.equal(matrice[PAD_ID], torch.zeros(4))
    # "Salma" est dans les deux fichiers -> moyenne (1+3)/2 = 2.0
    assert torch.allclose(matrice[vocab.token_to_id["Salma"]], torch.tensor([2.0, 0.0, 0.0, 0.0]))
    # "Tétouan" trouvé via fallback minuscule "tétouan"
    assert torch.allclose(matrice[vocab.token_to_id["Tétouan"]], torch.tensor([0.0, 0.0, 1.0, 0.0]))
    assert stats["trouves_exact"] == 3
    assert stats["trouves_minuscule"] == 1
    assert stats["oov"] == 1

    # Vérifie compatibilité directe avec build_embedding d'Aya
    cfg = BiLSTMConfig(vocab_size=len(vocab), embedding_dim=4, hidden_dim=8, dropout=0.5)
    emb = build_embedding(
        cfg,
        vocab,
        pretrained_weights=matrice,
        pretrained_vocabulary_fingerprint=vocab.fingerprint,
        freeze=False,
    )
    assert emb.weight.shape == (len(vocab), 4)


def test_aligner_embeddings_dimension_invalide(tmp_path):
    vocab = Vocabulary.build([{"split": "train", "lang": "fr", "tokens": ["Salma"]}])
    mauvais = tmp_path / "bad.vec"
    mauvais.write_text("1 300\nSalma " + " ".join(["0.1"] * 300) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Dimension fastText attendue 100"):
        aligner_embeddings_fasttext(vocab, [mauvais], embedding_dim=100)

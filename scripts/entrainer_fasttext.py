"""Entraînement du BiLSTM bilingue avec embeddings pré-entraînés fastText (.vec).

Reprend exactement le vocabulaire officiel, les partitions et la boucle d'entraînement
(`discreta.training.trainer.fit`) pour comparer à paramètres égaux avec le BiLSTM appris de zéro.

Exemple (sur Colab / GPU) :
    python scripts/entrainer_fasttext.py --vec cc.fr.300.vec cc.en.300.vec \\
        --embedding-dim 300 --dropout 0.5 --device cuda \\
        --output-dir resultats/bilstm/fasttext_d05
"""

import argparse
import json
from pathlib import Path

from discreta.data.dataset import NERDataset
from discreta.data.partitions import load_partition_records
from discreta.models import BiLSTMConfig
from discreta.models.fasttext import aligner_embeddings_fasttext
from discreta.training.config import TrainingConfig
from discreta.training.prepare import load_official_vocabulary, load_training_records
from discreta.training.trainer import fit, require_evaluator


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = TrainingConfig()
    parser.add_argument("--vec", nargs="+", required=True, type=Path, help="Fichiers .vec fastText (FR/EN)")
    parser.add_argument("--output-dir", required=True, type=Path, help="Dossier de sortie du run")
    parser.add_argument("--embedding-dim", type=int, default=300)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, choices=(0.3, 0.5), default=0.5)
    parser.add_argument("--freeze", action="store_true", help="Geler les embeddings fastText")
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--epochs", type=int, default=defaults.max_epochs)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--device", choices=("cpu", "cuda"), default=defaults.device)
    parser.add_argument("--patience", type=int, default=defaults.patience)
    args = parser.parse_args(argv)

    if args.output_dir.exists():
        parser.error("Le dossier de sortie existe déjà.")

    settings = TrainingConfig(
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_epochs=args.epochs,
        seed=args.seed,
        device=args.device,
        patience=args.patience or None,
    )
    require_evaluator()
    vocab = load_official_vocabulary()
    architecture = BiLSTMConfig(
        len(vocab),
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    )

    weights, stats = aligner_embeddings_fasttext(
        vocab, args.vec, embedding_dim=args.embedding_dim, seed=args.seed
    )
    print("Couverture fastText :", json.dumps(stats, ensure_ascii=False))

    train = NERDataset(load_training_records(), vocab, strict_bio=True)
    val = NERDataset(load_partition_records("val"), vocab, strict_bio=True)
    result = fit(
        architecture,
        vocab,
        train,
        val,
        config=settings,
        output_dir=args.output_dir,
        pretrained_weights=weights,
        pretrained_vocabulary_fingerprint=vocab.fingerprint,
        freeze=args.freeze,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "fasttext_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Meilleure époque val : {result.best_epoch}, checkpoint : {result.checkpoint}")


if __name__ == "__main__":
    main()

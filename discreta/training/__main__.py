"""Run one official random-embedding experiment after vocabulary preparation.

From the repository root, use a fresh directory for each run, for example
python -m discreta.training --dropout 0.3 --output-dir resultats/bilstm/random_d03

For the pretrained variant use training.fit with the same datasets and the
pretrained_weights, pretrained_vocabulary_fingerprint and freeze arguments.
"""

import argparse
from pathlib import Path

import torch

from discreta.data.dataset import NERDataset
from discreta.data.partitions import load_partition_records
from discreta.models import BiLSTMConfig
from .config import TrainingConfig
from .prepare import load_official_vocabulary, load_training_records
from .trainer import fit, require_evaluator


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = TrainingConfig()
    parser.add_argument("--output-dir", required=True, type=Path, help="New run directory")
    parser.add_argument("--dropout", type=float, choices=(0.3, 0.5), default=0.3)
    parser.add_argument("--embedding-dim", type=int, default=100)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--epochs", type=int, default=defaults.max_epochs)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--device", choices=("cpu", "cuda"), default=defaults.device)
    parser.add_argument("--threads", type=int,
                        help="CPU intra-op threads for this process, with one inter-op thread")
    parser.add_argument("--max-grad-norm", type=float, help="Enable gradient norm clipping")
    parser.add_argument("--patience", type=int, default=defaults.patience,
                        help="Epochs without improvement before stopping, 0 disables")
    parser.add_argument("--repair-bio", action="store_true",
                        help="Opt into BIO repair before scoring. Default scores raw predictions.")
    args = parser.parse_args(argv)
    if args.output_dir.exists():
        parser.error("Output directory already exists. Choose a new experiment directory.")
    if args.threads is not None:
        if args.threads < 1:
            parser.error("--threads must be positive")
        torch.set_num_interop_threads(1)
        torch.set_num_threads(args.threads)
    try:
        settings = TrainingConfig(
            batch_size=args.batch_size, learning_rate=args.learning_rate, max_epochs=args.epochs,
            seed=args.seed, device=args.device, patience=args.patience or None,
            max_grad_norm=args.max_grad_norm, repair_bio=args.repair_bio,
        )
        require_evaluator()
        vocab = load_official_vocabulary()
        architecture = BiLSTMConfig(
            len(vocab), embedding_dim=args.embedding_dim, hidden_dim=args.hidden_dim,
            dropout=args.dropout,
        )
    except (ValueError, FileNotFoundError, RuntimeError) as error:
        parser.error(str(error))
    train = NERDataset(load_training_records(), vocab, strict_bio=True)
    val = NERDataset(load_partition_records("val"), vocab, strict_bio=True)
    result = fit(architecture, vocab, train, val, config=settings, output_dir=args.output_dir)
    print(f"Best validation epoch {result.best_epoch}, checkpoint {result.checkpoint}")


if __name__ == "__main__":
    main()

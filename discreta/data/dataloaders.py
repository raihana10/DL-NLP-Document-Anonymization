"""Reproducible PyTorch loaders for prepared, single-partition NER datasets."""

from dataclasses import dataclass
from typing import Literal

import torch
from torch.utils.data import DataLoader

from .collate import collate_ner_batch
from .dataset import NERDataset
from .partitions import SUPPORTED_SPLITS


@dataclass(frozen=True, slots=True)
class DataLoaderConfig:
    """CPU defaults. Opting into drop_last affects training only.

    All evaluation splits include every sentence. With workers on Windows,
    start iteration inside an if __name__ == "__main__" guard in scripts.
    """

    batch_size: int = 32
    num_workers: int = 0
    seed: int = 42
    pin_memory: bool = False
    drop_last: bool = False

    def __post_init__(self) -> None:
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if type(self.num_workers) is not int or self.num_workers < 0:
            raise ValueError("num_workers must be a non-negative integer")
        if type(self.seed) is not int or not 0 <= self.seed < 2**64:
            raise ValueError("seed must be an unsigned 64-bit integer")
        if not isinstance(self.pin_memory, bool):
            raise TypeError("pin_memory must be a boolean")
        if not isinstance(self.drop_last, bool):
            raise TypeError("drop_last must be a boolean")


def _check_partition(dataset: NERDataset, split: str) -> None:
    if not isinstance(dataset, NERDataset):
        raise TypeError(f"{split} dataset must be an NERDataset instance")
    if not len(dataset):
        raise ValueError(f"{split} dataset cannot be empty")
    if dataset.split != split:
        raise ValueError(f"Expected split {split!r}, got {dataset.split!r}")


def validate_vocabulary_compatibility(
    train_dataset: NERDataset,
    val_dataset: NERDataset,
    test_dataset: NERDataset | None = None,
    *,
    maroc_dataset: NERDataset | None = None,
) -> None:
    """Check partition roles and token ID agreement before using datasets together.

    Call with just train and val before building individual loaders for model
    selection. Matching mappings do not establish official training-data provenance.
    """
    _check_partition(train_dataset, "train")
    for split, dataset in (("val", val_dataset), ("test", test_dataset), ("maroc", maroc_dataset)):
        if split != "val" and dataset is None:
            continue
        _check_partition(dataset, split)
        if dataset.vocabulary_fingerprint != train_dataset.vocabulary_fingerprint:
            raise ValueError(
                f"Incompatible vocabulary mapping for {split} dataset. "
                "Encode it with the training vocabulary or an equivalent mapping."
            )


def build_dataloader(
    dataset: NERDataset,
    split: Literal["train", "val", "test", "maroc"],
    config: DataLoaderConfig | None = None,
) -> DataLoader:
    """Build one loader with a private generator that advances across epochs.

    Rebuild with the same seed and source order for corresponding experiment
    runs. Reproducible sentence order alone does not seed model initialization
    or dropout, or guarantee reproducible training.
    """
    if config is None:
        config = DataLoaderConfig()
    if not isinstance(config, DataLoaderConfig):
        raise TypeError("config must be a DataLoaderConfig instance")
    if split not in SUPPORTED_SPLITS:
        raise ValueError(f"Unsupported split: {split!r}")
    _check_partition(dataset, split)

    training = split == "train"
    if training and config.drop_last and len(dataset) < config.batch_size:
        raise ValueError(
            f"drop_last=True would produce zero training batches for {len(dataset)} "
            f"records with batch_size={config.batch_size}. Reduce batch_size or set drop_last=False."
        )
    generator = torch.Generator(device="cpu").manual_seed(config.seed)
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=training,
        num_workers=config.num_workers,
        collate_fn=collate_ner_batch,
        pin_memory=config.pin_memory,
        drop_last=training and config.drop_last,
        generator=generator,
    )


def build_dataloaders(
    train_dataset: NERDataset,
    val_dataset: NERDataset,
    test_dataset: NERDataset,
    config: DataLoaderConfig | None = None,
    *,
    maroc_dataset: NERDataset | None = None,
) -> dict[str, DataLoader]:
    """Opt into maroc only for final evaluation, never for dropout selection."""
    validate_vocabulary_compatibility(
        train_dataset, val_dataset, test_dataset, maroc_dataset=maroc_dataset
    )
    loaders = {
        "train": build_dataloader(train_dataset, "train", config),
        "val": build_dataloader(val_dataset, "val", config),
        "test": build_dataloader(test_dataset, "test", config),
    }
    if maroc_dataset is not None:
        loaders["maroc"] = build_dataloader(maroc_dataset, "maroc", config)
    return loaders

"""Prepare the shared vocabulary offline with python -m discreta.training.prepare.

Use the six local CoNLL-U files from the revision recorded in the accompanying
vocabulary.metadata.json. The initial download records the same source info in
ignored wikineural/source.json. The published metadata suffices on other hosts.
"""

import hashlib
import json
from collections import Counter
from pathlib import Path

from discreta import donnees
from discreta.data.dataset import validate_sentence_record
from discreta.data.partitions import load_partition_records
from discreta.data.vocabulary import Vocabulary


VOCABULARY_PATH = donnees.RACINE / "modeles" / "bilstm" / "vocabulary.json"


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _vocabulary_checksum(path: Path) -> str:
    # Git may check the JSON out with either CRLF or LF. Hash the LF form.
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check_sources(metadata: dict, *splits: str) -> None:
    """Verify only the requested corpus files and the original fixed indices."""
    require_local_corpus(*splits)
    if _sha256(donnees.FICHIER_INDICES) != metadata["indices_sha256"]:
        raise ValueError("Fixed training indices have changed")
    for lang in donnees.LANGUES:
        for split in splits:
            name = f"{lang}/{split}.conllu"
            if _sha256(donnees.DOSSIER_CORPUS / name) != metadata["files"][name]["sha256"]:
                raise ValueError(f"Corpus checksum mismatch for {name}")


def require_local_corpus(*splits: str) -> None:
    """Prevent the shared loader from implicitly downloading missing partitions."""
    for split in splits:
        for lang in donnees.LANGUES:
            path = donnees.DOSSIER_CORPUS / lang / f"{split}.conllu"
            if not path.is_file():
                raise FileNotFoundError(f"Missing local corpus file {path}. No download attempted.")


def load_training_records() -> list[dict]:
    """Require the exact bilingual CRF selection, including its source order."""
    require_local_corpus("train")
    indices = donnees.charger_indices()
    expected = []
    for lang in donnees.LANGUES:
        selected = indices[lang]
        if (len(selected) != donnees.TAILLE_TRAIN or selected != sorted(set(selected))
                or any(type(i) is not int or i < 0 for i in selected)):
            raise ValueError(f"Invalid fixed training indices for {lang}")
        expected.extend((lang, index) for index in selected)
    records = load_partition_records("train")
    if [(r["lang"], r["indice"]) for r in records] != expected:
        raise ValueError("Training records differ from the shared fixed indices")
    return records


def prepare_vocabulary(path: Path = VOCABULARY_PATH) -> dict:
    """Check held-out overlaps using the team's comparison rule before saving.

    Only training records reach Vocabulary.build. Held-out labels and tokens
    never participate in ranking, frequency filtering or model selection.
    """
    path = Path(path)
    manifest = path.with_suffix(".metadata.json")
    require_local_corpus(*donnees.PARTITIONS)
    source = manifest if manifest.exists() else donnees.DOSSIER_CORPUS / "source.json"
    metadata = json.loads(source.read_text(encoding="utf-8"))
    metadata.setdefault("indices_sha256", _sha256(donnees.FICHIER_INDICES))
    check_sources(metadata, *donnees.PARTITIONS)
    train = load_training_records()
    for record in train:
        validate_sentence_record(record, strict_bio=True)
    sizes = {"train": dict(Counter(r["lang"] for r in train))}
    train_forms = {donnees.forme_simple(r["tokens"]) for r in train}
    overlaps = {}
    for split in ("val", "test", "maroc"):
        rows = load_partition_records(split)
        sizes[split] = dict(Counter(r["lang"] for r in rows))
        if set(sizes[split]) != set(donnees.LANGUES):
            raise ValueError(f"Missing language in {split}")
        if split != "maroc":
            for lang, count in sizes[split].items():
                if count != metadata["files"][f"{lang}/{split}.conllu"]["sentences"]:
                    raise ValueError(f"Unexpected {lang} {split} sentence count")
        for record in rows:
            validate_sentence_record(record, strict_bio=True)
        overlaps[split] = sum(donnees.forme_simple(r["tokens"]) in train_forms for r in rows)
        del rows
    if any(overlaps.values()):
        raise ValueError(f"Possible training leakage (held-out sentences): {overlaps}")

    vocab = Vocabulary.build(train)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = Vocabulary.load(path)
        if (existing.fingerprint != vocab.fingerprint or existing.min_freq != vocab.min_freq
                or existing.frequencies != vocab.frequencies):
            raise FileExistsError(f"Refusing to replace a different vocabulary at {path}")
    else:
        vocab.save(path)
    summary = {
        "sentences": sizes, "train_overlaps": overlaps, "size": len(vocab),
        "fingerprint": vocab.fingerprint, "first_tokens": vocab.id_to_token[:10],
    }
    metadata.update(summary, min_freq=vocab.min_freq, vocabulary_sha256=_sha256(path),
                    vocabulary_lf_sha256=_vocabulary_checksum(path))
    manifest.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {**summary, "path": str(path)}


def load_official_vocabulary(path: Path = VOCABULARY_PATH) -> Vocabulary:
    """Check the training inputs and mapping before starting an experiment."""
    metadata = json.loads(path.with_suffix(".metadata.json").read_text(encoding="utf-8"))
    check_sources(metadata, "train", "val")
    if _vocabulary_checksum(path) != metadata["vocabulary_lf_sha256"]:
        raise ValueError("Vocabulary file checksum mismatch")
    vocabulary = Vocabulary.load(path)
    if vocabulary.fingerprint != metadata["fingerprint"]:
        raise ValueError("Vocabulary fingerprint mismatch")
    return vocabulary


if __name__ == "__main__":
    print(json.dumps(prepare_vocabulary(), ensure_ascii=False, indent=2))

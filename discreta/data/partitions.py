"""Bridge the shared corpus loader and the bilingual NER pipeline.

Use prepared tokens directly with NERDataset(..., strict_bio=True). The API
tokenizer splits some elisions, possessives and hyphenated words differently
from the Moroccan corpus. Never retokenize the gold sentences.

For val, test and maroc, join unpadded predictions to records by batch ID.
Export one UTF-8 JSONL row per sentence in source order with langue (from lang),
indice when present, tokens, tags and pred. Use analyse.metriques.scores_par_langue
or evaluer_fichier_jsonl with reparer=False to match the original strict IOB2
CRF protocol. Keep the returned total/fr/en score dictionaries unchanged.
"""

from discreta import donnees


SUPPORTED_SPLITS = (*donnees.PARTITIONS, "maroc")


def load_partition_records(split: str) -> list[dict]:
    """Adapt metadata only. The shared loader owns sampling, normalization and BIO repair.

    WikiNEuRal splits may download missing corpus files on first use. Only train
    may build the vocabulary, only val selects settings, and maroc is evaluation-only.
    """
    if split not in SUPPORTED_SPLITS:
        raise ValueError(f"Unsupported split: {split!r}")

    records = []
    seen = set()
    for position, source in enumerate(donnees.charger_partition(split)):
        lang = source["langue"]
        # Source indices are local to each language and split. Keep a separate
        # namespace for rows without an index, stable in the loader's fixed order.
        index = source.get("indice")
        suffix = f"row-{position}" if index is None else str(index)
        record_id = f"{split}-{lang}-{suffix}"
        if record_id in seen:
            raise ValueError(f"Duplicate source sentence: {record_id}")
        seen.add(record_id)
        record = {
            "id": record_id,
            "lang": lang,
            "split": split,
            "tokens": source["tokens"],
            "tags": source["tags"],
        }
        if index is not None:
            record["indice"] = index
        records.append(record)
    return records

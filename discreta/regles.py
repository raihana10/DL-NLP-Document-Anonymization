"""Translate regex detections for the shared API and position-based masking."""

from .detection.regex_detector import detect_regex_entities


def detecter_regles(texte: str) -> list[dict[str, str | int]]:
    """Keep the detector's original Unicode spans, ordering and email priority."""
    return [
        {
            "debut": entity["start"],
            "fin": entity["end"],
            "type": "TELEPHONE" if entity["type"] == "PHONE" else entity["type"],
            "texte": entity["text"],
            "source": "regle",
        }
        for entity in detect_regex_entities(texte)
    ]

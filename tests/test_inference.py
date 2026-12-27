"""Deployment contract, using tiny CPU models without any optimization steps."""

import json
import subprocess
import sys

import pytest
import torch

from discreta import inference
from discreta.data.labels import LABEL_TO_ID
from discreta.data.vocabulary import UNK_ID, Vocabulary
from discreta.inference import Predictor, file_sha256, load_predictor
from discreta.masquage import masquer_texte, resoudre_chevauchements
from discreta.models import BiLSTMConfig, BiLSTMNER
from discreta.regles import detecter_regles
from discreta.tokenizer import extraire_entites_bio, tokeniser_avec_positions
from discreta.training import load_best_checkpoint


@pytest.fixture
def bundle(tmp_path, synthetic_train_records):
    vocab = Vocabulary.build(synthetic_train_records)
    vocab.save(tmp_path / "vocabulary.json")
    config = BiLSTMConfig(len(vocab), embedding_dim=5, hidden_dim=4, dropout=.5)
    model = BiLSTMNER(config, vocab)
    weights = tmp_path / "weights.pt"
    torch.save(model.state_dict(), weights)
    meta = {
        "format_version": 1, "model_config": config.to_dict(), "freeze": False,
        "vocabulary_fingerprint": vocab.fingerprint, "label_to_id": dict(LABEL_TO_ID),
        "weights_sha256": file_sha256(weights),
    }
    torch.save({**meta, "model_state": model.state_dict()}, tmp_path / "best.pt")
    for name, obj in (("metadata", meta), ("config", config.to_dict())):
        (tmp_path / f"{name}.json").write_text(json.dumps(obj), encoding="utf-8")
    return tmp_path


def test_checkpoint_equivalence_unknown_alignment_and_inference_mode(bundle):
    deployed = load_predictor(bundle)
    assert not deployed.model.training
    vocab = deployed.vocabulary
    checkpoint = Predictor(load_best_checkpoint(bundle / "best.pt", vocab), vocab)
    sentences = [["Élodie", "out-of-vocab!", "Rabat", "."], ["John"], ["The", "Cup"]]
    assert vocab.get_id(sentences[0][1]) == UNK_ID
    seen = []
    deployed.model.register_forward_pre_hook(
        lambda model, args: seen.append((torch.is_inference_mode_enabled(), args[0].tolist()))
    )
    predictions = deployed.predict_batch(sentences)
    assert seen[0][0] and seen[0][1][0] == vocab.encode(sentences[0])
    assert predictions == checkpoint.predict_batch(sentences) == deployed.predict_batch(sentences)
    assert list(map(len, predictions)) == [4, 1, 2]
    assert deployed.predict_tags([]) == []
    assert deployed.predict_tags(sentences[0]) == predictions[0]
    with pytest.raises(TypeError):
        deployed.predict_tags("Rabat")
    with pytest.raises(ValueError):
        deployed.predict_tags(["John", ""])


def test_raw_bio_and_default_reuse(bundle, monkeypatch):
    predictor = load_predictor(bundle)
    with torch.no_grad():
        predictor.model.classifier.weight.zero_()
        predictor.model.classifier.bias.zero_()
        predictor.model.classifier.bias[LABEL_TO_ID["I-PER"]] = 1
    calls = []
    monkeypatch.setattr(inference, "load_predictor", lambda: calls.append(1) or predictor)
    inference._default_predictor.cache_clear()
    try:
        for _ in range(2):
            assert inference.predict_tags(["Zoé", "Idrissi"]) == ["I-PER", "I-PER"]
        assert calls == [1]
    finally:
        inference._default_predictor.cache_clear()


def test_masking_contract(bundle):
    predictor = load_predictor(bundle)
    with torch.no_grad():
        predictor.model.classifier.weight.zero_()
        predictor.model.classifier.bias.zero_()
        predictor.model.classifier.bias[LABEL_TO_ID["B-PER"]] = 1
    text = "Élodie 😀 l’équipe zoe@example.com 0612345678"
    positions = tokeniser_avec_positions(text)
    tokens = [p.texte for p in positions]
    assert "'" in tokens
    tags = predictor.predict_tags(tokens)
    entities = extraire_entites_bio(text, positions, tags, reparer=False)
    merged = resoudre_chevauchements(entities + detecter_regles(text))
    assert all(e["texte"] == text[e["debut"]:e["fin"]] for e in merged)
    masked = masquer_texte(text, merged)
    assert masked.startswith("[PER]") and masked.endswith("[EMAIL] [TELEPHONE]")


@pytest.mark.parametrize("file", ["vocabulary.json", "metadata.json", "config.json", "weights.pt"])
def test_missing_file(bundle, file):
    (bundle / file).unlink()
    with pytest.raises(FileNotFoundError):
        load_predictor(bundle)


@pytest.mark.parametrize("issue", ["fingerprint", "mapping", "configuration", "checksum"])
def test_corrupt_bundle(bundle, issue):
    path = bundle / "metadata.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    if issue == "fingerprint":
        meta["vocabulary_fingerprint"] = "changed"
    elif issue == "mapping":
        meta["label_to_id"]["O"] = 8
    elif issue == "configuration":
        meta["model_config"]["dropout"] = .3
    else:
        (bundle / "weights.pt").write_bytes(b"damaged")
    path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match=issue):
        load_predictor(bundle)


def test_deployment_without_training_or_evaluator_imports(bundle):
    subprocess.run([sys.executable, "-B", "-c", """
import sys
from discreta.inference import load_predictor
assert len(load_predictor(sys.argv[1]).predict_tags(['X'])) == 1
assert not {'analyse.metriques', 'seqeval', 'discreta.training'} & sys.modules.keys()
""", str(bundle)], check=True)


def test_compatible_json_and_jsonl(bundle):
    pytest.importorskip("seqeval")
    from analyse.metriques import evaluer_fichier_jsonl, scores_par_langue
    from discreta.training.evaluate import predict_partition, save_results

    examples = [
        {"langue": "fr", "indice": 3, "tokens": ["Zoé"], "tags": ["B-PER"]},
        {"langue": "en", "indice": 1, "tokens": ["In", "London"], "tags": ["O", "B-LOC"]},
    ]
    pred = predict_partition(load_predictor(bundle), examples, 2)
    scores = scores_par_langue(examples, pred, reparer=False)
    save_results(bundle, "val", examples, pred, scores)
    path = bundle / "val_predictions.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert rows == [{**ex, "pred": tags} for ex, tags in zip(examples, pred, strict=True)]
    assert json.loads((bundle / "val_scores.json").read_text(encoding="utf-8")) == scores
    assert evaluer_fichier_jsonl(path, reparer=False) == scores
    with pytest.raises(ValueError, match="length"):
        save_results(bundle, "bad", examples, [[], []], scores)

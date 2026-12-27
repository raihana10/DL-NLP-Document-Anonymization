"""Small CPU experiments only. Controlled metric values test selection, not NER quality."""

import json
import sys

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from discreta.data.collate import collate_ner_batch
from discreta.data.dataloaders import DataLoaderConfig, build_dataloader
from discreta.data.dataset import NERDataset
from discreta.data.labels import LABEL_PAD_ID, decode_labels
from discreta.data.vocabulary import Vocabulary
from discreta.models import BiLSTMConfig, BiLSTMNER
from discreta.training import TrainingConfig, fit, load_best_checkpoint, train_epoch, validate
from discreta.training import trainer


@pytest.fixture
def data(synthetic_train_records, synthetic_val_records):
    vocab = Vocabulary.build(synthetic_train_records)
    # Unequal lengths and a short final batch exercise both kinds of weighting.
    synthetic_val_records.append({
        "id": "short", "split": "val", "lang": "fr", "tokens": ["Pluie"], "tags": ["O"]
    })
    return (
        BiLSTMConfig(len(vocab), embedding_dim=5, hidden_dim=4),
        vocab, NERDataset(synthetic_train_records, vocab), NERDataset(synthetic_val_records, vocab),
    )


def controlled_scores(monkeypatch, values, repair=False):
    """Feed known outcomes through the shared scorer signature without implementing metrics."""
    outcomes = iter(values)

    def evaluate(examples, predictions, *, reparer):
        assert reparer is repair
        assert [r["langue"] for r in examples] == ["fr", "en", "fr"]
        assert [len(p) for p in predictions] == [4, 4, 1]
        return {"total": {
            "micro": {"precision": 0.4, "recall": 0.6, "f1": next(outcomes)},
            "macro_f1": 0.3, "par_type": {"PER": {"recall": 0.7}},
        }}

    monkeypatch.setattr(trainer, "require_evaluator", lambda: evaluate)


def test_training_defaults():
    cfg = TrainingConfig()
    assert (cfg.batch_size, cfg.learning_rate, cfg.max_epochs) == (32, 0.001, 10)
    assert (cfg.seed, cfg.device, cfg.patience) == (42, "cpu", 3)
    assert not cfg.repair_bio and cfg.max_grad_norm is None


@pytest.mark.parametrize(("field", "invalid"), [
    ("batch_size", 0), ("batch_size", True), ("learning_rate", -1),
    ("learning_rate", float("nan")), ("learning_rate", True), ("max_epochs", 1.5),
    ("max_epochs", 0), ("seed", False), ("seed", -1), ("seed", 2**64),
    ("device", "cuda"), ("patience", 0), ("patience", False),
    ("max_grad_norm", float("inf")), ("max_grad_norm", 0), ("repair_bio", 1),
])
def test_invalid_config(field, invalid):
    with pytest.raises((TypeError, ValueError), match=field):
        TrainingConfig(**{field: invalid})


def test_validation_is_ordered_unpadded_token_weighted_and_no_grad(data):
    config, vocab, _, val = data
    model = BiLSTMNER(config, vocab)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    loader = build_dataloader(val, "val", DataLoaderConfig(batch_size=2))
    modes = []
    handle = model.register_forward_hook(
        lambda m, args, output: modes.append((m.training, torch.is_grad_enabled()))
    )
    result = validate(model, loader)
    handle.remove()
    assert modes == [(False, False), (False, False)]
    assert all(torch.equal(value, before[k]) for k, value in model.state_dict().items())
    assert all(p.grad is None for p in model.parameters())
    assert len(result.predictions) == len(result.examples) == len(val)
    losses = []
    for i, (row, pred) in enumerate(zip(result.examples, result.predictions, strict=True)):
        item = val[i]
        assert row == {
            "id": item["id"], "langue": item["lang"], "tokens": item["tokens"], "tags": item["tags"]
        }
        logits = model(item["input_ids"][None], torch.tensor([item["length"]]))[0]
        assert pred == decode_labels(logits.argmax(-1).tolist())
        losses.append(nn.functional.cross_entropy(logits, item["label_ids"], reduction="none"))
    assert result.loss == pytest.approx(torch.cat(losses).mean().item())


def test_train_loss_excludes_padding_and_weights_each_token_equally(data):
    _, vocab, train, _ = data
    model = BiLSTMNER(BiLSTMConfig(len(vocab), embedding_dim=4, hidden_dim=3, dropout=0), vocab)
    loader = build_dataloader(train, "train", DataLoaderConfig(batch_size=4))
    batch = collate_ner_batch(train)
    logits = model(batch["input_ids"], batch["lengths"])
    valid = batch["label_ids"] != LABEL_PAD_ID
    expected = nn.functional.cross_entropy(logits[valid], batch["label_ids"][valid])
    # Keep the same weights throughout to compare different batch boundaries.
    loss = train_epoch(model, loader, torch.optim.SGD(model.parameters(), lr=0))
    assert loss == pytest.approx(expected.item())


@pytest.mark.parametrize("mode", ["random", "frozen", "finetuned"])
def test_parameter_updates_and_clipping(data, mode):
    config, vocab, train, _ = data
    options = {}
    if mode != "random":
        options = dict(
            pretrained_weights=torch.randn(len(vocab), config.embedding_dim),
            pretrained_vocabulary_fingerprint=vocab.fingerprint, freeze=mode == "frozen",
        )
    model = BiLSTMNER(config, vocab, **options).eval()
    initial = model.embedding.weight.detach().clone()
    classifier = model.classifier.weight.detach().clone()
    adam = torch.optim.Adam(model.parameters(), lr=0.001)
    train_epoch(model, build_dataloader(train, "train"), adam, max_grad_norm=0.05)
    assert model.training
    assert not torch.equal(model.classifier.weight, classifier)
    assert torch.equal(model.embedding.weight, initial) == (mode == "frozen")
    assert (model.embedding.weight.grad is None) == (mode == "frozen")
    norm = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None]).norm()
    assert 0 < norm <= 0.050001


@pytest.mark.parametrize("problem", ["loss", "gradient"])
def test_nonfinite_aborts_before_step(data, problem):
    config, vocab, train, _ = data
    model = BiLSTMNER(config, vocab)
    if problem == "loss":
        model.classifier.register_forward_hook(lambda m, args, output: output * float("nan"))
    else:
        model.classifier.weight.register_hook(lambda grad: grad * float("nan"))
    adam = torch.optim.Adam(model.parameters())
    with pytest.raises(FloatingPointError, match=problem):
        train_epoch(model, build_dataloader(train, "train"), adam)
    assert not adam.state


def test_history_patience_and_best_reload(data, tmp_path, monkeypatch):
    controlled_scores(monkeypatch, [0.2, 0.6, 0.6, 0.4], repair=True)
    config, vocab, _, _ = data
    run = tmp_path / "run"
    result = fit(
        *data, config=TrainingConfig(max_epochs=8, patience=2, repair_bio=True),
        output_dir=run, pretrained_weights=torch.randn(len(vocab), config.embedding_dim),
        pretrained_vocabulary_fingerprint=vocab.fingerprint, freeze=True,
    )
    assert result.best_epoch == 2
    assert len(result.history) == 4
    saved = json.loads((run / "history.json").read_text(encoding="utf8"))
    assert saved["history"] == result.history and saved["best_epoch"] == 2
    assert saved["model_config"] == config.to_dict()
    assert saved["vocabulary_fingerprint"] == vocab.fingerprint
    assert saved["training_config"]["repair_bio"] and saved["optimizer"] == "Adam"
    best = saved["history"][1]
    assert best["val_micro_f1"] == 0.6 and best["val_macro_f1"] == 0.3
    assert best["val_precision"] == 0.4 and best["val_recall"] == 0.6
    assert best["val_per_recall"] == 0.7
    assert best["train_loss"] > 0 and best["val_loss"] > 0 and best["duration_seconds"] > 0
    state = torch.load(result.checkpoint, weights_only=True, map_location="cpu")
    assert state["epoch"] == 2 and state["val_micro_f1"] == 0.6
    restored = load_best_checkpoint(result.checkpoint, vocab)
    assert not restored.training and not restored.embedding.weight.requires_grad
    for name, weight in result.model.state_dict().items():
        assert torch.equal(weight, restored.state_dict()[name])
    other = Vocabulary({**vocab.frequencies, "John": 100})
    with pytest.raises(ValueError, match="fingerprint"):
        load_best_checkpoint(result.checkpoint, other)
    with pytest.raises(FileExistsError):
        fit(*data, output_dir=run)


def test_seeded_runs_and_disabled_early_stopping(data, tmp_path, monkeypatch):
    settings = TrainingConfig(max_epochs=2, batch_size=3, patience=None)
    controlled_scores(monkeypatch, [0.3, 0.2] * 2)
    a, b = [fit(*data, config=settings, output_dir=tmp_path / name) for name in ("a", "b")]
    assert len(a.history) == len(b.history) == 2
    for left, right in zip(a.history, b.history, strict=True):
        assert left["train_loss"] == right["train_loss"]
        assert left["val_loss"] == right["val_loss"]
    assert all(torch.equal(p, q) for p, q in zip(a.model.parameters(), b.model.parameters(), strict=True))


@pytest.mark.parametrize("split", ["test", "maroc"])
def test_rejects_held_out_splits_before_scoring_or_updates(data, synthetic_test_records, split, tmp_path):
    config, vocab, train, val = data
    held_out = NERDataset([{**row, "split": split} for row in synthetic_test_records], vocab)
    loader = build_dataloader(held_out, split)
    model = BiLSTMNER(config, vocab)
    with pytest.raises(ValueError, match=split):
        train_epoch(model, loader, torch.optim.Adam(model.parameters()))
    with pytest.raises(ValueError, match=split):
        validate(model, loader)
    for pair in ((train, held_out), (held_out, val)):
        with pytest.raises(ValueError, match=split):
            fit(config, vocab, *pair, output_dir=tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()


def test_rejects_validation_sampler_that_drops_or_reorders(data):
    config, vocab, _, val = data
    model = BiLSTMNER(config, vocab)
    for options in ({"drop_last": True}, {"shuffle": True}):
        loader = DataLoader(val, collate_fn=collate_ner_batch, batch_size=2, **options)
        with pytest.raises(ValueError, match="source order"):
            validate(model, loader)


def test_no_fallback_if_shared_evaluator_is_missing(data, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "analyse.metriques", None)
    with pytest.raises(RuntimeError, match="seqeval"):
        fit(*data, output_dir=tmp_path / "no-scores")
    assert not (tmp_path / "no-scores").exists()

"""Small bilingual device checks. Run this file in Colab before official training."""

import json

import pytest
import torch

from discreta.data.dataloaders import build_dataloader
from discreta.data.dataset import NERDataset
from discreta.data.vocabulary import Vocabulary
from discreta.models import BiLSTMConfig, BiLSTMNER
from discreta.training import TrainingConfig, fit, load_best_checkpoint, validate
from discreta.training import __main__ as cli


def test_cuda_unavailable_never_falls_back(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert TrainingConfig().device == "cpu"
    with pytest.raises(ValueError, match="CUDA is unavailable"):
        TrainingConfig(device="cuda")
    out = tmp_path / "run"
    with pytest.raises(SystemExit):
        cli.main(["--device", "cuda", "--output-dir", str(out)])
    assert "CUDA is unavailable" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="Requires a CUDA runtime (run in Colab)"
    )),
])
def test_device_training_and_portable_checkpoint(
    device, synthetic_train_records, synthetic_val_records, tmp_path, monkeypatch,
):
    pytest.importorskip("seqeval")
    vocab = Vocabulary.build(synthetic_train_records)
    train = NERDataset(synthetic_train_records, vocab)
    val = NERDataset(synthetic_val_records, vocab)
    config = BiLSTMConfig(len(vocab), embedding_dim=8, hidden_dim=6)
    seen = set()
    forward = BiLSTMNER.forward
    loss = torch.nn.CrossEntropyLoss.forward

    def inspect_forward(self, input_ids, lengths):
        assert input_ids.device == self.embedding.weight.device
        assert input_ids.device.type == device and lengths.device.type == "cpu"
        seen.add(("model", self.training))
        return forward(self, input_ids, lengths)

    def inspect_loss(self, logits, labels):
        assert labels.device == logits.device and labels.device.type == device
        assert logits.dtype == torch.float32 and labels.dtype == torch.long
        seen.add(("loss", torch.is_grad_enabled()))
        return loss(self, logits, labels)

    with monkeypatch.context() as patch:
        patch.setattr(BiLSTMNER, "forward", inspect_forward)
        patch.setattr(torch.nn.CrossEntropyLoss, "forward", inspect_loss)
        result = fit(config, vocab, train, val, output_dir=tmp_path / "run",
                     config=TrainingConfig(device=device, max_epochs=2, batch_size=2))
    assert seen == {(stage, training) for stage in ("model", "loss") for training in (True, False)}
    assert all(p.device.type == device for p in result.model.parameters())
    state = torch.load(result.checkpoint, weights_only=True)
    assert all(t.device.type == "cpu" for t in state["model_state"].values())
    assert state["training_config"]["device"] == device
    history = json.loads((result.checkpoint.parent / "history.json").read_text(encoding="utf-8"))
    assert history["best_epoch"] == state["epoch"] == result.best_epoch
    if device == "cuda":
        assert history["controls"]["gpu"] == torch.cuda.get_device_name()

    cpu = load_best_checkpoint(result.checkpoint, vocab)
    assert not cpu.training and all(p.device.type == "cpu" for p in cpu.parameters())
    restored = load_best_checkpoint(result.checkpoint, vocab, device=device)
    for param, copy in zip(result.model.parameters(), restored.parameters(), strict=True):
        assert torch.equal(param, copy)
    loader = build_dataloader(val, "val")
    original = validate(result.model, loader)
    assert validate(restored, loader).predictions == original.predictions
    assert validate(cpu, loader).loss == pytest.approx(original.loss, rel=1e-5)
    assert original.loss == pytest.approx(result.history[result.best_epoch - 1]["val_loss"])

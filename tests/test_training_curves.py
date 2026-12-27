"""Exercise the real evaluator and reports with small, temporary bilingual runs."""

import json

import pytest
import torch

from discreta.data.dataloaders import build_dataloader
from discreta.data.dataset import NERDataset
from discreta.data.vocabulary import Vocabulary
from discreta.training import TrainingConfig, load_best_checkpoint, validate
from discreta.training import __main__ as cli
from discreta.training import curves


def test_raw_strict_entity_metrics_by_language():
    pytest.importorskip("seqeval")
    from analyse.metriques import scores_par_langue

    gold = [
        {"langue": "fr", "tags": ["B-PER", "O", "B-LOC"]},
        {"langue": "en", "tags": ["B-PER", "O", "B-LOC"]},
    ]
    pred = [["B-PER", "O", "B-LOC"], ["I-PER", "O", "B-ORG"]]
    scores = scores_par_langue(gold, pred, reparer=False)
    assert scores["total"]["micro"] == {"precision": .6667, "recall": .5, "f1": .5714}
    assert scores["total"]["macro_f1"] == .4444
    assert scores["total"]["par_type"]["PER"]["recall"] == .5
    for lang, expected in (("fr", 1.), ("en", 0.)):
        assert set(scores[lang]["micro"].values()) == {expected}
        assert scores[lang]["macro_f1"] == scores[lang]["par_type"]["PER"]["recall"] == expected


def test_controlled_cli_runs_and_reports(
    synthetic_train_records, synthetic_val_records, tmp_path, monkeypatch,
):
    pytest.importorskip("seqeval")
    pytest.importorskip("matplotlib")
    from analyse.metriques import scores_par_langue

    vocab = Vocabulary.build(synthetic_train_records)
    monkeypatch.setattr(cli, "load_official_vocabulary", lambda: vocab)
    monkeypatch.setattr(cli, "load_training_records", lambda: synthetic_train_records)
    monkeypatch.setattr(cli, "load_partition_records", {"val": synthetic_val_records}.__getitem__)
    val = NERDataset(synthetic_val_records, vocab)
    paths = [tmp_path / "a", tmp_path / "b"]
    histories = []
    for dropout, path in zip((.3, .5), paths):
        cli.main(["--dropout", str(dropout), "--output-dir", str(path)])
        run = json.loads((path / "history.json").read_text(encoding="utf-8"))
        histories.append(run)
        assert TrainingConfig(**run["training_config"]) == TrainingConfig()
        assert not run["pretrained"] and not run["freeze"] and run["optimizer"] == "Adam"
        model = run["model_config"]
        assert (model["embedding_dim"], model["hidden_dim"], model["dropout"]) == (100, 128, dropout)
        best = max(run["history"], key=lambda row: row["val_micro_f1"])
        state = torch.load(path / "best.pt", map_location="cpu", weights_only=True)
        assert run["best_epoch"] == state["epoch"] == best["epoch"]
        assert type(state["val_micro_f1"]) is float
        restored = load_best_checkpoint(path / "best.pt", vocab)
        result = validate(restored, build_dataloader(val, "val"))
        scores = scores_par_langue(result.examples, result.predictions, reparer=False)
        assert scores == best["scores"]
        assert state["val_micro_f1"] == scores["total"]["micro"]["f1"]
    assert histories[0]["controls"] == histories[1]["controls"]
    assert set(histories[0]["controls"]["partitions_sha256"]) == {"train", "val"}

    out = tmp_path / "comparison"
    curves.main([str(paths[1]), str(paths[0]), "--output-dir", str(out)])
    assert (out / "learning_curves.png").read_bytes().startswith(b"\x89PNG")
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    for row, run in zip(summary["runs"], histories, strict=True):
        best = run["history"][run["best_epoch"] - 1]
        assert row["best_epoch"] == best["epoch"]
        assert row["at_best_epoch"]["val_per_recall"] == best["val_per_recall"]
        assert row["at_best_epoch"]["val_micro_f1"] == best["val_micro_f1"]
        assert row["epochs_recorded"] == len(run["history"])
        assert row["overfitting_signal"]
    a, b = summary["runs"]
    delta = b["at_best_epoch"]["val_micro_f1"] - a["at_best_epoch"]["val_micro_f1"]
    assert summary["best_micro_f1_delta_0.5_minus_0.3"] == pytest.approx(delta)
    single = curves.generate_report(paths[:1], tmp_path / "single")
    assert single == {"runs": [a]}

    # Damaged or mismatched histories must fail before a comparison is written.
    invalid = tmp_path / "invalid"
    history = paths[1] / "history.json"
    for change, message in [
        ({"controls": {**histories[1]["controls"], "initial_weights_sha256": "changed"}}, "controls"),
        ({"best_epoch": 0}, "best epoch"),
        ({"history": []}, "Empty"),
        ({"training_config": {**histories[1]["training_config"], "repair_bio": True}}, "raw BIO"),
    ]:
        history.write_text(json.dumps({**histories[1], **change}), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            curves.generate_report(paths, invalid)
    assert not invalid.exists()


def test_threads_are_process_local_cli_options(tmp_path, monkeypatch):
    changes = []
    monkeypatch.setattr(torch, "set_num_threads", lambda n: changes.append(("intra", n)))
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda n: changes.append(("inter", n)))

    def stop_before_loading():
        raise RuntimeError("stop")

    monkeypatch.setattr(cli, "require_evaluator", stop_before_loading)
    for threads in ("0", "4"):
        with pytest.raises(SystemExit):
            cli.main(["--output-dir", str(tmp_path / "unused"), "--threads", threads])
    assert changes == [("inter", 1), ("intra", 4)]

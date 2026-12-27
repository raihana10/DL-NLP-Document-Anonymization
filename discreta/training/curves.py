"""Plot one training history or compare the two controlled random-embedding runs.

Pass run directories containing history.json to python -m discreta.training.curves.
Only recorded epochs are plotted, including when early stopping differs by run.
"""

import argparse
import json
import math
from pathlib import Path


def _read_run(directory):
    run = json.loads((Path(directory) / "history.json").read_text(encoding="utf-8"))
    if run["format_version"] != 1 or run["selection_metric"] != "val_micro_f1":
        raise ValueError("Expected a validation micro-F1 training history")
    rows = run["history"]
    if not rows:
        raise ValueError("Empty training history")
    for epoch, row in enumerate(rows, 1):
        if row["epoch"] != epoch:
            raise ValueError("Expected consecutive epochs starting at 1")
        for key in ("train_loss", "val_loss", "val_micro_f1", "val_per_recall"):
            value = row[key]
            if key == "val_per_recall" and value is None:
                continue  # No PER in this evaluation. Leave a gap in the curve.
            score = key in ("val_micro_f1", "val_per_recall")
            if (type(value) not in (int, float) or not math.isfinite(value)
                    or value < 0 or (score and value > 1)):
                raise ValueError(f"Invalid {key} at epoch {epoch}")
    best = max(rows, key=lambda r: r["val_micro_f1"])
    if run["best_epoch"] != best["epoch"]:
        raise ValueError("Recorded best epoch differs from earliest maximum validation micro F1")
    return run


def _check_pair(a, b):
    if {run["model_config"]["dropout"] for run in (a, b)} != {0.3, 0.5}:
        raise ValueError("Expected dropout 0.3 and 0.5")
    for run in (a, b):
        config = run["training_config"]
        if (run["pretrained"] or run["freeze"] or run["optimizer"] != "Adam"
                or config["repair_bio"] or not run.get("controls")):
            raise ValueError("Expected controlled random embeddings, Adam and raw BIO scoring")
        n = len(run["history"])
        stopped = config["patience"] and n - run["best_epoch"] == config["patience"]
        if n != config["max_epochs"] and not stopped:
            raise ValueError("Cannot compare incomplete runs")
    for key in ("controls", "training_config", "vocabulary_fingerprint", "label_to_id"):
        if a[key] != b[key]:
            raise ValueError(f"Runs differ in {key}")
    if {**a["model_config"], "dropout": b["model_config"]["dropout"]} != b["model_config"]:
        raise ValueError("Model settings differ beyond dropout")


def _summarize(run):
    rows = run["history"]
    best = rows[run["best_epoch"] - 1]
    later = rows[run["best_epoch"]:]
    # A widening loss gap is a warning, not a statistical diagnosis.
    divergence = [r["epoch"] for r in later if r["train_loss"] < best["train_loss"]
                  and r["val_loss"] > best["val_loss"]]
    return {
        "dropout": run["model_config"]["dropout"],
        "epochs_recorded": len(rows),
        "best_epoch": best["epoch"],
        "at_best_epoch": {k: best[k] for k in (
            "train_loss", "val_loss", "val_precision", "val_recall",
            "val_micro_f1", "val_macro_f1", "val_per_recall",
        )},
        "final_minus_best_micro_f1": round(rows[-1]["val_micro_f1"] - best["val_micro_f1"], 4),
        "lower_train_higher_val_loss_than_best": divergence,
        "overfitting_signal": (
            "No epochs after the best epoch" if not later else
            "Possible overfitting after the best epoch" if divergence else
            "No post-best loss divergence observed"
        ),
    }


def _plot(runs, path):
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    fig = Figure(figsize=(13, 4.5), dpi=150)
    axes = fig.subplots(1, 3)
    fig.subplots_adjust(left=.055, right=.98, bottom=.23, top=.76, wspace=.24)
    fig.text(.055, .89, "Bilingual BiLSTM   /   Learning curves", fontsize=16, weight="bold")
    for ax, title in zip(axes, ("Token loss", "Validation micro F1", "Validation PER recall")):
        ax.set_title(title, loc="left", pad=10)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("Epoch")
        ax.grid(axis="y", alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
        if ax != axes[0]:
            ax.set_ylim(-.04, 1.04)
    for run, color in zip(runs, ("#2254a3", "#b34516")):
        rows = run["history"]
        epochs = [r["epoch"] for r in rows]
        name = f"Dropout {run['model_config']['dropout']}"
        # Concentric markers keep both series visible when their scores coincide.
        outer = len(runs) == 2 and run is runs[0]
        axes[0].plot(epochs, [r["train_loss"] for r in rows], "o--",
                     color=color, ms=5 if outer else 3, label=f"{name} · train")
        for ax, key in zip(axes, ("val_loss", "val_micro_f1", "val_per_recall")):
            ax.plot(epochs, [r[key] for r in rows], "o-", ms=7 if outer else 4,
                    color=color, label=f"{name} · validation")
        best = rows[run["best_epoch"] - 1]
        axes[1].plot(best["epoch"], best["val_micro_f1"], "*", color=color,
                     ms=21 if outer else 13, mec="white", zorder=3, label=f"{name} · best")
    handles, labels = axes[0].get_legend_handles_labels()
    stars, names = axes[1].get_legend_handles_labels()
    fig.legend(handles + stars[1::2], labels + names[1::2], loc="lower center",
               ncol=3 * len(runs), frameon=False, fontsize=9)
    fig.savefig(path)


def generate_report(run_dirs, output_dir):
    """Write learning_curves.png and summary.json to a fresh report directory."""
    if len(run_dirs) not in (1, 2):
        raise ValueError("Supply one or two run directories")
    runs = sorted(map(_read_run, run_dirs), key=lambda r: r["model_config"]["dropout"])
    if len(runs) == 2:
        _check_pair(*runs)
    summary = {"runs": [_summarize(run) for run in runs]}
    if len(runs) == 2:
        low, high = [row["at_best_epoch"]["val_micro_f1"] for row in summary["runs"]]
        summary["best_micro_f1_delta_0.5_minus_0.3"] = round(high - low, 4)
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=False)
    _plot(runs, path / "learning_curves.png")
    (path / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        summary = generate_report(args.runs, args.output_dir)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

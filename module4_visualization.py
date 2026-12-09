"""Generate real scientific plots only from per-image CSV and training histories."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay

from config import EVALUATION, MODEL_NAMES, MODELS
from evaluation_metrics import metric_values
from model_registry import verify_checkpoint


def verified_predictions(directory=EVALUATION, *, manifest=None, check_checkpoints=False):
    directory = Path(directory)
    report = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    expected_rows = None
    if manifest is not None:
        if report["manifest_digest"] != manifest["digest"]:
            raise ValueError("Evaluation summary belongs to another data split")
        expected_rows = {r["index"]: r["label"] for r in manifest["rows"]
                         if r["split"] == "test"}
        if report["test_count"] != len(expected_rows):
            raise ValueError("Evaluation summary has the wrong test set size")
    data = {}
    for name, record in report["models"].items():
        if name not in MODEL_NAMES:
            raise ValueError(f"Unexpected model {name}")
        if check_checkpoints:
            suffix = ".joblib" if name.startswith("hog_") else ".keras"
            checkpoint = MODELS / (name + suffix)
            meta = verify_checkpoint(checkpoint, manifest)
            if meta["name"] != name or meta["sha256"] != record["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint no longer matches evaluation for {name}")
        if Path(record["prediction_file"]).name != record["prediction_file"]:
            raise ValueError("Prediction filename cannot refer to another directory")
        with (directory / record["prediction_file"]).open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != report["test_count"]:
            raise ValueError(f"Wrong number of predictions for {name}")
        ids = [int(row["sample_id"]) for row in rows]
        if len(set(ids)) != len(ids):
            raise ValueError(f"Repeated indices in {name}")
        y_true = np.array([int(row["y_true"]) for row in rows])
        if expected_rows is not None:
            if sorted(ids) != sorted(expected_rows):
                raise ValueError(f"{name} was evaluated on the wrong test IDs")
            if any(int(label) != expected_rows[index] for index, label in zip(ids, y_true)):
                raise ValueError(f"{name} test labels mismatch the frozen manifest")
        scores = np.array([float(row["y_prob"]) for row in rows])
        cutoff = record["threshold"]
        if any(int(row["y_pred"]) != int(p >= cutoff) for row, p in zip(rows, scores)):
            raise ValueError(f"Predicted labels differ from probabilities for {name}")
        if any(abs(float(row["threshold"]) - cutoff) > 1e-12 for row in rows):
            raise ValueError(f"Predictions and summary threshold differ for {name}")
        actual = metric_values(y_true, scores, cutoff)
        for key, value in actual.items():
            expected = record["metrics"][key]
            if value is None and expected is None:
                continue
            if abs(value - expected) > 1e-10:
                raise ValueError(f"Metric {key} does not match predictions for {name}")
        data[name] = {"ids": ids, "truth": y_true, "scores": scores,
                      "predicted": (scores >= cutoff).astype(int)}
    if data:
        references = list(data.values())[0]
        for name, row in data.items():
            if row["ids"] != references["ids"] or not np.array_equal(row["truth"], references["truth"]):
                raise ValueError(f"{name} has a different test set or label order")
    return report, data


def plot_learning_curves(histories, destination):
    """Plot recorded epochs in chronological order across training stages."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    fine_tune_start = None

    for model_index, (name, stages) in enumerate(histories):
        color = colors[model_index % len(colors)]
        combined = {key: [] for key in ("accuracy", "val_accuracy", "loss", "val_loss")}
        epoch_offset = 0
        for stage, history in stages.items():
            if name == "mobilenetv2" and stage == "fine_tune":
                fine_tune_start = epoch_offset + 0.5
            for key in combined:
                combined[key].extend(history[key])
            epoch_offset += len(history["accuracy"])

        epochs = range(1, epoch_offset + 1)
        for metric, axis in (("accuracy", axes[0]), ("loss", axes[1])):
            axis.plot(epochs, combined[metric], color=color, label=f"{name} train")
            axis.plot(epochs, combined["val_" + metric], color=color,
                      linestyle="--", label=f"{name} validation")

    for axis, title in zip(axes, ("Accuracy", "Loss")):
        axis.set_title(title)
        axis.set_xlabel("Epoch (continuous across training stages)")
        if fine_tune_start is not None:
            axis.axvline(fine_tune_start, color="gray", linestyle=":", linewidth=1.3)
            axis.text(fine_tune_start + .25, .97, "Fine-tuning begins",
                      transform=axis.get_xaxis_transform(), fontsize=8,
                      ha="left", va="top", color="dimgray")
        axis.grid(alpha=.25)
        axis.legend(fontsize=7)

    fig.tight_layout()
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def render_charts(directory=EVALUATION):
    directory = Path(directory)
    report, data = verified_predictions(directory)
    # Clear plots from previous evaluations before writing this run's figures.
    for filename in ("confusion_matrices.png", "roc_curves.png",
                     "precision_recall_curves.png", "learning_curves.png"):
        (directory / filename).unlink(missing_ok=True)
    if not data:
        return []
    files = []
    names = [name for name in MODEL_NAMES if name in data]
    fig, axes = plt.subplots(1, len(names), figsize=(5 * len(names), 4.5), squeeze=False)
    for axis, name in zip(axes[0], names):
        d = data[name]
        ConfusionMatrixDisplay.from_predictions(
            d["truth"], d["predicted"], labels=[0, 1],
            display_labels=["Uninfected", "Parasitized"], ax=axis,
            colorbar=False, values_format="d",
        )
        axis.set_title(name)
        axis.tick_params(axis="x", labelrotation=20)
    fig.tight_layout()
    fig.savefig(directory / "confusion_matrices.png", dpi=160)
    files.append("confusion_matrices.png")
    plt.close(fig)

    for kind, filename in (("roc", "roc_curves.png"),
                           ("pr", "precision_recall_curves.png")):
        fig, ax = plt.subplots(figsize=(8, 6))
        for name in names:
            d = data[name]
            if kind == "roc":
                RocCurveDisplay.from_predictions(d["truth"], d["scores"], name=name, ax=ax)
            else:
                PrecisionRecallDisplay.from_predictions(d["truth"], d["scores"],
                                                       name=name, ax=ax)
        ax.set_title("ROC on common test set" if kind == "roc"
                     else "Precision–Recall on common test set")
        ax.grid(alpha=.25)
        fig.tight_layout()
        fig.savefig(directory / filename, dpi=160)
        files.append(filename)
        plt.close(fig)

    histories = []
    for name in ("custom_cnn", "mobilenetv2"):
        meta = MODELS / (name + ".keras.json")
        if not meta.exists() or name not in report["models"]:
            continue
        record = json.loads(meta.read_text(encoding="utf-8"))
        seed = record.get("training", {}).get("seed")
        path = MODELS / f"{name}_seed{seed}_history.json"
        if path.exists():
            histories.append((name, json.loads(path.read_text(encoding="utf-8"))))
    if histories:
        plot_learning_curves(histories, directory / "learning_curves.png")
        files.append("learning_curves.png")
    return files


if __name__ == "__main__":
    print(render_charts())

"""Plots and reports are reconstructed from auditable per-image predictions."""

import csv
import json

import pytest

from data_loader import manifest_payload
from evaluation_metrics import bootstrap_intervals, metric_values
from module4_visualization import render_charts, verified_predictions
from research_report import write_report


@pytest.fixture
def evaluation(tmp_path):
    records = [{"index": i, "label": i % 2, "sha256": f"{i:064x}"}
               for i in range(100)]
    manifest = manifest_payload(records, seed=17, dataset_version="1.0.0")
    ids = [r["index"] for r in manifest["rows"] if r["split"] == "test"]
    labels = [r["label"] for r in manifest["rows"] if r["split"] == "test"]
    summary = {
        "dataset_version": "1.0.0", "seed": 17,
        "manifest_digest": manifest["digest"], "test_count": len(ids),
        "bootstrap_draws": 15, "models": {}, "pending": ["custom_cnn", "mobilenetv2"],
    }
    for name in ("hog_knn", "hog_svm"):
        probabilities = [(.82 if y else .14) if name == "hog_knn"
                         else (.65 if y else .25) for y in labels]
        path = tmp_path / f"{name}_test_predictions.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["sample_id", "y_true", "y_prob", "y_pred", "threshold"])
            for index, truth, p in zip(ids, labels, probabilities):
                writer.writerow([index, truth, p, int(p >= .5), .5])
        summary["models"][name] = {
            "prediction_file": path.name, "threshold": .5,
            "checkpoint_sha256": "0" * 64,
            "metrics": metric_values(labels, probabilities, .5),
            "bootstrap_95_ci": bootstrap_intervals(labels, probabilities, .5, draws=15),
            "latency_ms_per_image": 1.1, "model_size_bytes": 128,
        }
    (tmp_path / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return tmp_path, manifest


def test_csv_metrics_charts_and_report_are_consistent(evaluation):
    directory, manifest = evaluation
    summary, predictions = verified_predictions(directory, manifest=manifest)
    assert len(predictions) == 2
    assert summary["test_count"] == len(predictions["hog_knn"]["ids"])
    (directory / "learning_curves.png").write_bytes(b"stale history")
    assert render_charts(directory) == [
        "confusion_matrices.png", "roc_curves.png", "precision_recall_curves.png"
    ]
    assert not (directory / "learning_curves.png").exists()
    for filename in ("confusion_matrices.png", "roc_curves.png",
                     "precision_recall_curves.png"):
        assert (directory / filename).stat().st_size > 100
    report = write_report(directory).read_text(encoding="utf-8")
    assert "seed 17" in report
    assert "hog_svm" in report
    assert "Custom CNN" in report


def test_modified_predictions_cannot_support_unchanged_summary(evaluation):
    directory, manifest = evaluation
    path = directory / "hog_knn_test_predictions.csv"
    content = path.read_text(encoding="utf-8")
    path.write_text(content.replace(",0.14,0,", ",0.99,0,"), encoding="utf-8")
    with pytest.raises(ValueError, match="Predicted labels"):
        verified_predictions(directory, manifest=manifest)


def test_wrong_test_set_rejected_even_if_summary_self_consistent(evaluation, monkeypatch, tmp_path):
    directory, manifest = evaluation
    wrong = dict(manifest, digest="wrong manifest digest")
    with pytest.raises(ValueError, match="another data split"):
        verified_predictions(directory, manifest=wrong)
    import module4_visualization

    monkeypatch.setattr(module4_visualization, "MODELS", tmp_path / "missing_models")
    with pytest.raises(FileNotFoundError):
        verified_predictions(directory, manifest=manifest, check_checkpoints=True)

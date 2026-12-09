"""Regression checks for reproducible demo samples and paired error reporting."""

import csv
import hashlib

import numpy as np
import pytest

import export_samples
from export_samples import select_examples
from research_report import paired_deep_learning_errors


def test_demo_sample_selection_reproducible_and_split_limited():
    rows = [
        {"index": i, "label": i % 2, "split": "test" if i < 20 else "train"}
        for i in range(40)
    ]
    manifest = {"rows": rows}
    selected = select_examples(manifest, per_class=4, seed=42)
    assert selected == select_examples(manifest, per_class=4, seed=42)
    assert len(selected) == len(set(selected)) == 8
    assert all(i < 20 for i in selected)
    assert sum(rows[i]["label"] == 0 for i in selected) == 4
    assert sum(rows[i]["label"] == 1 for i in selected) == 4
    assert select_examples(manifest, per_class=None) == list(range(20))
    with pytest.raises(ValueError, match="Only"):
        select_examples(manifest, per_class=11)


def test_paired_errors_count_shared_false_negatives_and_disagreements():
    ids = [0, 1, 2, 3, 4, 5]
    truth = np.array([0, 0, 1, 1, 1, 0])
    predictions = {
        "custom_cnn": {
            "ids": ids, "truth": truth,
            "predicted": np.array([0, 0, 1, 1, 0, 1]),
        },
        "mobilenetv2": {
            "ids": ids, "truth": truth,
            "predicted": np.array([0, 1, 1, 0, 0, 0]),
        },
    }
    measured = paired_deep_learning_errors(predictions)
    assert measured["both_correct"] == 2
    assert measured["cnn_only_correct"] == 2
    assert measured["mobilenet_only_correct"] == 1
    assert measured["both_wrong"] == 1
    assert measured["shared_false_negative"] == 1
    assert measured["shared_false_positive"] == 0
    assert measured["example_shared_fn_ids"] == [4]
    assert 0 <= measured["mcnemar_exact_p"] <= 1


def test_sample_exports_from_multiple_splits_keep_one_valid_catalog(monkeypatch, tmp_path):
    images = [np.full((6, 7, 3), index * 40, dtype=np.uint8) for index in range(4)]
    rows = []
    for index, image in enumerate(images):
        rows.append({
            "index": index, "label": index % 2,
            "split": "test" if index < 2 else "validation",
            "sha256": hashlib.sha256(
                str(image.shape).encode("ascii") + image.tobytes()
            ).hexdigest(),
        })
    manifest = {"rows": rows, "digest": "test-digest"}
    monkeypatch.setattr(export_samples, "load_manifest", lambda: manifest)
    monkeypatch.setattr(export_samples, "check_source", lambda _: None)
    monkeypatch.setattr(export_samples, "iter_cached_examples",
                        lambda: iter(zip(images, [row["label"] for row in rows])))

    assert export_samples.export_samples(output=tmp_path, split="test", per_class=None) == 2
    assert export_samples.export_samples(output=tmp_path, split="validation", per_class=None) == 2
    assert export_samples.export_samples(output=tmp_path, split="test", per_class=None) == 2

    with (tmp_path / "catalog.csv").open(newline="", encoding="utf-8") as stream:
        catalog = list(csv.DictReader(stream))
    assert len(catalog) == 4
    assert {row["split"] for row in catalog} == {"test", "validation"}
    assert all((tmp_path / row["filename"]).is_file() for row in catalog)

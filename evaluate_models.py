"""Evaluate all available trained models against the SAME frozen test indices."""

import argparse
import csv
import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from skimage.color import rgb2gray
from skimage.feature import hog
from skimage.transform import resize

from audit_cached_data import iter_cached_examples
from config import EVALUATION, MODELS, MODEL_NAMES
from data_loader import check_source, dataset_for_split, load_manifest
from evaluation_metrics import bootstrap_intervals, metric_values, select_threshold
from inference import load_keras_model, predict_probability
from model_registry import verify_checkpoint, write_metadata


def hog_vector(rgb):
    small = resize(rgb2gray(rgb), (64, 64), anti_aliasing=True)
    return hog(small, orientations=9, pixels_per_cell=(8, 8),
               cells_per_block=(2, 2), block_norm="L2-Hys").astype(np.float32)


def hog_data(manifest, *, max_train=6000):
    train_rows = [r for r in manifest["rows"] if r["split"] == "train"]
    count = min(max_train, len(train_rows))
    selected = train_rows
    if count < len(train_rows):
        selected, _ = train_test_split(
            train_rows, train_size=count, stratify=[r["label"] for r in train_rows],
            random_state=manifest["seed"],
        )
    index_map = {row["index"]: row for row in selected}
    index_map.update({row["index"]: row for row in manifest["rows"]
                      if row["split"] in ("validation", "test")})
    values = {part: [] for part in ("train", "validation", "test")}
    for i, (rgb, label) in enumerate(iter_cached_examples()):
        if i in index_map:
            row = index_map[i]
            if row["label"] != int(label):
                raise ValueError(f"Label drift for TFDS sample {i}")
            started = time.perf_counter()
            features = hog_vector(rgb)
            preprocessing_ms = (time.perf_counter() - started) * 1000
            values[row["split"]].append((i, row["label"], features, preprocessing_ms))
    arrays = {}
    for part, value in values.items():
        value.sort(key=lambda item: item[0])
        if not value:
            raise ValueError(f"No HOG features for {part}")
        arrays[part] = (
            np.array([v[0] for v in value], dtype=int),
            np.array([v[1] for v in value], dtype=int),
            np.stack([v[2] for v in value]),
            float(np.mean([v[3] for v in value])),
        )
    return arrays


def train_hog(manifest, arrays):
    MODELS.mkdir(parents=True, exist_ok=True)
    train_ids, train_labels, train_x, _ = arrays["train"]
    _, val_labels, val_x, _ = arrays["validation"]
    specifications = {
        "hog_knn": KNeighborsClassifier(n_neighbors=3, n_jobs=-1),
        "hog_svm": SVC(kernel="rbf", C=1.0, probability=True, random_state=manifest["seed"]),
    }
    for name, classifier in specifications.items():
        path = MODELS / f"{name}.joblib"
        pipeline = make_pipeline(StandardScaler(), classifier)
        pipeline.fit(train_x, train_labels)
        val_probs = pipeline.predict_proba(val_x)[:, list(pipeline.classes_).index(1)]
        threshold = select_threshold(val_labels, val_probs)
        joblib.dump(pipeline, path)
        write_metadata(
            path, name=name, manifest=manifest,
            source="evaluate_models.py (HOG baseline, train only)",
            threshold=threshold,
            training={"seed": manifest["seed"], "train_sample_indices": train_ids.tolist(),
                      "train_count": len(train_ids), "selection": "validation F1",
                      "classifier_hyperparameters": classifier.get_params(),
                      "feature_scaling": "StandardScaler"},
        )
        print(f"Trained {name} on {len(train_ids)} train samples")


def _evaluate_hog(name, manifest, arrays):
    path = MODELS / f"{name}.joblib"
    meta = verify_checkpoint(path, manifest)
    pipeline = joblib.load(path)
    ids, labels, features, preprocessing_ms = arrays["test"]
    start = time.perf_counter()
    probabilities = pipeline.predict_proba(features)[:, list(pipeline.classes_).index(1)]
    elapsed_ms = preprocessing_ms + (time.perf_counter() - start) * 1000 / len(ids)
    return path, meta, ids, labels, probabilities, elapsed_ms


def _evaluate_deep(name, manifest, batch_size):
    path = MODELS / f"{name}.keras"
    meta = verify_checkpoint(path, manifest)
    if meta["name"] != name:
        raise ValueError(f"Incorrect checkpoint identity in {path}")
    model = load_keras_model(path)
    ids, labels, probabilities = [], [], []
    start = time.perf_counter()
    for images, truth, index in dataset_for_split(
        manifest, "test", name, batch_size=batch_size, include_indices=True
    ):
        probabilities.extend(predict_probability(model, images).tolist())
        labels.extend(truth.numpy().tolist())
        ids.extend(index.numpy().tolist())
    elapsed_ms = (time.perf_counter() - start) * 1000 / len(ids)
    return path, meta, np.array(ids), np.array(labels), np.array(probabilities), elapsed_ms


def _store_predictions(name, ids, labels, scores, threshold):
    EVALUATION.mkdir(parents=True, exist_ok=True)
    path = EVALUATION / f"{name}_test_predictions.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sample_id", "y_true", "y_prob", "y_pred", "threshold"])
        for index, truth, probability in zip(ids, labels, scores):
            writer.writerow([int(index), int(truth), format(float(probability), ".17g"),
                             int(probability >= threshold), format(threshold, ".17g")])
    return path


def run_evaluation(*, train_baselines=False, batch_size=32, bootstrap=500):
    manifest = load_manifest()
    check_source(manifest, hash_check=True)
    available_hog = all((MODELS / f"{name}.joblib").exists()
                        for name in ("hog_knn", "hog_svm"))
    arrays = hog_data(manifest) if train_baselines or available_hog else None
    if train_baselines:
        train_hog(manifest, arrays)
    rows = {r["index"]: r["label"] for r in manifest["rows"] if r["split"] == "test"}
    expected_ids = sorted(rows)
    result = {
        "manifest_digest": manifest["digest"], "dataset_version": manifest["dataset_version"],
        "seed": manifest["seed"], "split_counts": manifest["split_counts"],
        "duplicate_groups": manifest["duplicate_groups"],
        "patient_grouping": manifest["patient_grouping"],
        "bootstrap_draws": bootstrap,
        "test_count": len(expected_ids), "models": {}, "pending": [],
    }
    for name in MODEL_NAMES:
        path = MODELS / (f"{name}.joblib" if name.startswith("hog_") else f"{name}.keras")
        if not path.exists():
            result["pending"].append(name)
            print(f"Pending checkpoint {name}: {path}")
            continue
        if name.startswith("hog_"):
            if arrays is None:
                arrays = hog_data(manifest)
            checkpoint, meta, ids, labels, scores, latency = _evaluate_hog(name, manifest, arrays)
        else:
            checkpoint, meta, ids, labels, scores, latency = _evaluate_deep(
                name, manifest, batch_size
            )
        ordering = np.argsort(ids)
        ids, labels, scores = ids[ordering], labels[ordering], scores[ordering]
        if list(map(int, ids)) != expected_ids:
            raise ValueError(f"{name} did not evaluate the complete common test split")
        if any(rows[int(i)] != int(label) for i, label in zip(ids, labels)):
            raise ValueError(f"{name} labels are not aligned with the manifest")
        threshold = float(meta["threshold"])
        metrics = metric_values(labels, scores, threshold)
        predictions = _store_predictions(name, ids, labels, scores, threshold)
        result["models"][name] = {
            "metrics": metrics, "bootstrap_95_ci": bootstrap_intervals(
                labels, scores, threshold, seed=manifest["seed"], draws=bootstrap),
            "threshold": threshold, "checkpoint_sha256": meta["sha256"],
            "checkpoint_path": str(checkpoint), "prediction_file": predictions.name,
            "latency_ms_per_image": latency, "model_size_bytes": checkpoint.stat().st_size,
        }
        print(f"{name}: n={len(labels)}, F1={metrics['f1']:.4f}, Recall={metrics['recall']:.4f}")
    result["complete"] = not result["pending"]
    EVALUATION.mkdir(parents=True, exist_ok=True)
    summary_tmp = EVALUATION / "summary.json.tmp"
    summary_tmp.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    summary_tmp.replace(EVALUATION / "summary.json")
    from module4_visualization import render_charts

    render_charts(EVALUATION)
    from research_report import write_report

    write_report(EVALUATION)
    print(f"Saved verified predictions, metrics and plots to {EVALUATION}")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-hog", action="store_true", help="Train HOG baselines from train split")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--bootstrap", type=int, default=500)
    args = parser.parse_args()
    run_evaluation(train_baselines=args.train_hog, batch_size=args.batch_size,
                   bootstrap=args.bootstrap)


if __name__ == "__main__":
    main()

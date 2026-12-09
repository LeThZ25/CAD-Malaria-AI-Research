"""Checkpoint provenance and strictly checked deployment metadata."""

import hashlib
import json
import zipfile
from pathlib import Path

from config import LEGACY_PATHS, MODELS


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def metadata_path(checkpoint):
    return Path(str(checkpoint) + ".json")


def write_metadata(checkpoint, *, name, manifest, source, threshold=0.5,
                   training=None):
    checkpoint = Path(checkpoint)
    record = {
        "name": name,
        "checkpoint": checkpoint.name,
        "sha256": sha256_file(checkpoint),
        "source": source,
        "architecture": name,
        "manifest_digest": manifest["digest"],
        "dataset_version": manifest["dataset_version"],
        "labels": {"0": "Uninfected", "1": "Parasitized"},
        "positive_class": 1,
        "input_size": [128, 128, 3] if name in ("custom_cnn", "mobilenetv2") else [64, 64],
        "preprocessing": {
            "custom_cnn": "TF bilinear RGB resize 128x128; float32 / 255",
            "mobilenetv2": "TF bilinear RGB resize 128x128; MobileNetV2 preprocess_input [-1,1]",
            "hog_knn": "skimage RGB grayscale resize 64x64 HOG 9/8x8/2x2",
            "hog_svm": "skimage RGB grayscale resize 64x64 HOG 9/8x8/2x2",
        }[name],
        "threshold": float(threshold),
        "training": training or {},
    }
    meta = metadata_path(checkpoint)
    meta.parent.mkdir(parents=True, exist_ok=True)
    meta.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return record


def verify_checkpoint(checkpoint, manifest=None):
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing checkpoint {checkpoint}")
    meta = metadata_path(checkpoint)
    if not meta.is_file():
        raise FileNotFoundError(f"Missing provenance metadata {meta}")
    record = json.loads(meta.read_text(encoding="utf-8"))
    if record["sha256"] != sha256_file(checkpoint):
        raise ValueError(f"Checkpoint checksum mismatch for {checkpoint}")
    if manifest is not None and record.get("manifest_digest") != manifest["digest"]:
        raise ValueError(f"Checkpoint trained on a different/unknown split: {checkpoint}")
    if record.get("labels") != {"0": "Uninfected", "1": "Parasitized"}:
        raise ValueError("Unknown checkpoint label mapping")
    if not 0 < float(record.get("threshold", -1)) < 1:
        raise ValueError("Invalid classification threshold")
    return record


def discover_model(name, *, allow_legacy=True):
    """Choose verified new checkpoint first; optionally allow historical demo."""
    path = MODELS / (name + ".keras")
    if path.is_file():
        return path, False
    if allow_legacy and name in LEGACY_PATHS and LEGACY_PATHS[name].is_file():
        return LEGACY_PATHS[name], True
    return None, False


def legacy_inventory():
    """Inspect historic .keras ZIP archives without treating metrics as verified."""
    details = {}
    for name, path in LEGACY_PATHS.items():
        if not path.exists():
            continue
        record = {"path": str(path), "size_bytes": path.stat().st_size,
                  "sha256": sha256_file(path), "provenance": "unverified historical",
                  "known_training_split": False, "verified_metrics": False}
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as archive:
                if "config.json" in archive.namelist():
                    model = json.loads(archive.read("config.json"))
                    config = model.get("config", {})
                    record["saved_model_class"] = model.get("class_name")
                    record["saved_model_name"] = config.get("name")
                    record["layers"] = [l.get("class_name") for l in config.get("layers", [])]
        details[name] = record
    return details

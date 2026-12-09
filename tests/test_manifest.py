"""The experiment split must be deterministic, stratified and duplicate-safe."""

import copy
import hashlib

import numpy as np
import pytest

from data_loader import check_source, digest, load_manifest, manifest_payload, save_manifest, split_records


@pytest.fixture
def records():
    rows = [{"index": index, "label": index // 100, "sha256": f"{index:064x}"}
            for index in range(200)]
    rows[18]["sha256"] = rows[19]["sha256"]
    rows[123]["sha256"] = rows[124]["sha256"]
    return rows


def test_manifest_reproducible_and_duplicate_safe(records, tmp_path):
    manifest = manifest_payload(records, seed=42, dataset_version="1.0.0")
    another = manifest_payload(list(reversed(records)), seed=42, dataset_version="1.0.0")
    assert manifest == another
    assert manifest["duplicate_groups"] == 2
    assert manifest["label_mapping"] == {"0": "Uninfected", "1": "Parasitized"}
    assignments = {row["index"]: row["split"] for row in manifest["rows"]}
    assert assignments[18] == assignments[19]
    assert assignments[123] == assignments[124]
    assert len(assignments) == len(records)
    assert set(assignments.values()) == {"train", "validation", "test"}
    for label in ("0", "1"):
        assert sum(manifest["split_counts"][split][label]
                   for split in ("train", "validation", "test")) == 100

    path = tmp_path / "manifest.json"
    save_manifest(manifest, path)
    assert load_manifest(path) == manifest
    with pytest.raises(FileExistsError):
        save_manifest(manifest, path)


def test_manifest_detects_relabeling_and_digest_changes(records, tmp_path):
    manifest = manifest_payload(records, seed=42, dataset_version="1.0.0")
    path = tmp_path / "manifest.json"
    tampered = copy.deepcopy(manifest)
    tampered["rows"][0]["label"] = 1
    save_manifest(tampered, path)
    with pytest.raises(ValueError, match="digest"):
        load_manifest(path)
    tampered["digest"] = digest({key: value for key, value in tampered.items()
                                  if key != "digest"})
    save_manifest(tampered, path, force=True)
    with pytest.raises(ValueError, match="count"):
        load_manifest(path)


def test_manifest_rejects_cross_split_duplicate_and_conflicting_label(records, tmp_path):
    conflicting = copy.deepcopy(records)
    conflicting[100]["sha256"] = conflicting[0]["sha256"]
    with pytest.raises(ValueError, match="conflicting labels"):
        split_records(conflicting)

    manifest = manifest_payload(records, seed=42, dataset_version="1.0.0")
    one = next(r for r in manifest["rows"] if r["split"] == "train")
    two = next(r for r in manifest["rows"] if r["split"] == "test")
    one["sha256"] = two["sha256"]
    manifest["digest"] = digest({key: value for key, value in manifest.items()
                                  if key != "digest"})
    path = tmp_path / "manifest.json"
    save_manifest(manifest, path)
    with pytest.raises(ValueError, match="leakage"):
        load_manifest(path)


def test_hash_check_detects_missing_and_extra_cache_records(monkeypatch):
    import data_loader

    images = [np.full((2, 2, 3), i, dtype=np.uint8) for i in range(20)]
    records = []
    for index, image in enumerate(images):
        fingerprint = hashlib.sha256(str(image.shape).encode("ascii") + image.tobytes())
        records.append({"index": index, "label": index % 2, "sha256": fingerprint.hexdigest()})
    manifest = manifest_payload(records, seed=42, dataset_version="1.0.0")
    monkeypatch.setattr(data_loader, "cache_metadata", lambda: ("1.0.0", [], [20]))

    monkeypatch.setattr(data_loader, "iter_cached_examples", lambda: iter(
        (image, i % 2) for i, image in enumerate(images[:-1])
    ))
    with pytest.raises(ValueError, match="missing records"):
        check_source(manifest, hash_check=True)

    monkeypatch.setattr(data_loader, "iter_cached_examples", lambda: iter(
        (image, i % 2) for i, image in enumerate(images + images[:1])
    ))
    with pytest.raises(ValueError, match="extra records"):
        check_source(manifest, hash_check=True)

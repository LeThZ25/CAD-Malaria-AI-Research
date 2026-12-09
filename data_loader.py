"""Stratified 70/15/15 split of TFDS malaria with duplicate-image grouping.

TFDS labels 0=Parasitized and 1=Uninfected are inverted throughout the project.
Manifest indices refer to the recorded TFDS version and deterministic file order.
"""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from audit_cached_data import cache_directory, cache_metadata, iter_cached_examples
from config import BATCH_SIZE, IMG_SIZE, MANIFEST, SEED


def digest(payload):
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def split_records(records, seed=SEED):
    """Allocate identical images to one split. Return sample rows sorted by index."""
    rows = sorted([dict(record) for record in records], key=lambda row: row["index"])
    if len({row["index"] for row in rows}) != len(rows):
        raise ValueError("Duplicate example index")
    groups = defaultdict(list)
    for row in rows:
        if row["label"] not in (0, 1):
            raise ValueError("Labels must be 0=Uninfected or 1=Parasitized")
        groups[row["sha256"]].append(row)
    if any(len({r["label"] for r in group}) != 1 for group in groups.values()):
        raise ValueError("Identical images have conflicting labels")

    n = len(rows)
    targets = {"train": int(.70 * n), "validation": int(.15 * n)}
    targets["test"] = n - sum(targets.values())
    per_label_total = Counter(r["label"] for r in rows)
    per_label_targets = {
        label: {
            "train": int(.70 * count),
            "validation": int(.15 * count),
            "test": count - int(.70 * count) - int(.15 * count),
        }
        for label, count in per_label_total.items()
    }
    counts = Counter()
    label_counts = defaultdict(Counter)
    rng = np.random.default_rng(seed)
    for label in (0, 1):
        blocks = [group for group in groups.values() if group[0]["label"] == label]
        rng.shuffle(blocks)
        blocks.sort(key=len, reverse=True)
        for group in blocks:
            # Relative fill balances minority labels and total split sizes.
            eligible = [part for part in targets if counts[part] + len(group) <= targets[part]]
            if not eligible:
                eligible = [part for part in targets if counts[part] < targets[part]]
            if not eligible:
                eligible = list(targets)
            chosen = min(
                eligible,
                key=lambda part: (
                    (label_counts[label][part] + len(group)) / max(per_label_targets[label][part], 1)
                    + .1 * (counts[part] + len(group)) / max(targets[part], 1)
                ),
            )
            for row in group:
                row["split"] = chosen
            counts[chosen] += len(group)
            label_counts[label][chosen] += len(group)
    return rows


def manifest_payload(records, *, seed, dataset_version):
    rows = split_records(records, seed=seed)
    counts = {
        part: {str(label): sum(r["label"] == label and r["split"] == part for r in rows)
               for label in (0, 1)}
        for part in ("train", "validation", "test")
    }
    payload = {
        "dataset": "tensorflow_datasets/malaria",
        "dataset_version": dataset_version,
        "example_order": "ascending TFRecord shard name, sequential records",
        "seed": seed,
        "ratios": [.70, .15, .15],
        "label_mapping": {"0": "Uninfected", "1": "Parasitized"},
        "patient_grouping": "not available: no verified patient identifier in TFDS malaria",
        "duplicate_groups": sum(c > 1 for c in Counter(r["sha256"] for r in rows).values()),
        "split_counts": counts,
        "rows": rows,
    }
    payload["digest"] = digest(payload)
    return payload


def save_manifest(payload, path=MANIFEST, *, force=False):
    path = Path(path)
    if path.exists() and not force:
        raise FileExistsError(f"{path} exists. Use --force to regenerate deliberately.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_manifest(path=MANIFEST):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    recorded_digest = payload.pop("digest")
    valid = digest(payload) == recorded_digest
    payload["digest"] = recorded_digest
    if not valid:
        raise ValueError("Manifest digest does not match its content")
    rows = payload["rows"]
    if len({row["index"] for row in rows}) != len(rows):
        raise ValueError("Repeated example indices in manifest")
    if sorted(row["index"] for row in rows) != list(range(len(rows))):
        raise ValueError("Manifest indices are not a complete TFDS dataset")
    if any(row["label"] not in (0, 1) for row in rows):
        raise ValueError("Manifest contains an unknown class label")
    if payload.get("label_mapping") != {"0": "Uninfected", "1": "Parasitized"}:
        raise ValueError("Manifest has an unexpected label mapping")
    by_sha = defaultdict(set)
    for row in rows:
        if len(row["sha256"]) != 64 or any(char not in "0123456789abcdef" for char in row["sha256"]):
            raise ValueError("Manifest contains an invalid SHA-256")
        by_sha[row["sha256"]].add(row["split"])
    if any(len(parts) > 1 for parts in by_sha.values()):
        raise ValueError("Image duplicate leakage between splits")
    if {r["split"] for r in rows} != {"train", "validation", "test"}:
        raise ValueError("Expected three nonempty splits")
    for part in ("train", "validation", "test"):
        for label in (0, 1):
            count = sum(row["split"] == part and row["label"] == label for row in rows)
            if payload["split_counts"][part][str(label)] != count:
                raise ValueError(f"Incorrect manifest count for {part}, label {label}")
    return payload


def tfds_source(*, download=False):
    if download:
        import tensorflow_datasets as tfds

        builder = tfds.builder("malaria", data_dir=str(cache_directory().parent.parent))
        builder.download_and_prepare()
    version, shards, counts = cache_metadata()
    import tensorflow as tf

    # Read each shard sequentially so manifest indices never depend on TFDS
    # interleave defaults, library version, or thread scheduling.
    raw = tf.data.TFRecordDataset([str(shard) for shard in shards], num_parallel_reads=1)

    def decode(serialized):
        fields = tf.io.parse_single_example(serialized, {
            "image": tf.io.FixedLenFeature([], tf.string),
            "label": tf.io.FixedLenFeature([], tf.int64),
        })
        image = tf.io.decode_image(fields["image"], channels=3,
                                   expand_animations=False)
        image = tf.ensure_shape(image, (None, None, 3))
        return image, fields["label"]

    return (
        raw.map(decode, num_parallel_calls=tf.data.AUTOTUNE),
        version,
        sum(counts),
    )


def prepare_manifest(*, download=False, seed=SEED):
    if download:
        import tensorflow_datasets as tfds

        tfds.builder("malaria", data_dir=str(cache_directory().parent.parent)).download_and_prepare()
    version, _, counts = cache_metadata()
    rows = []
    for index, (image, label) in enumerate(iter_cached_examples()):
        h = hashlib.sha256()
        h.update(str(image.shape).encode("ascii"))
        h.update(image.tobytes())
        rows.append({"index": index, "label": int(label), "sha256": h.hexdigest()})
    if sum(counts) != len(rows):
        raise ValueError(f"Dataset count mismatch {sum(counts)} != {len(rows)}")
    return manifest_payload(rows, seed=seed, dataset_version=version)


def check_source(manifest, *, hash_check=False):
    version, _, shard_counts = cache_metadata()
    count = sum(shard_counts)
    if version != manifest["dataset_version"] or count != len(manifest["rows"]):
        raise ValueError("TFDS dataset version/size changed since manifest creation")
    if manifest.get("example_order") != "ascending TFRecord shard name, sequential records":
        raise ValueError("Manifest example iteration order does not match the reader")
    if hash_check:
        inspected = 0
        for inspected, (image, label) in enumerate(iter_cached_examples(), start=1):
            if inspected > len(manifest["rows"]):
                raise ValueError("TFDS cache contains extra records")
            row = manifest["rows"][inspected - 1]
            h = hashlib.sha256()
            h.update(str(image.shape).encode("ascii"))
            h.update(image.tobytes())
            if (row["index"] != inspected - 1 or h.hexdigest() != row["sha256"]
                    or int(label) != row["label"]):
                raise ValueError(f"TFDS example {row['index']} changed; rebuild manifest and models")
        if inspected != len(manifest["rows"]):
            raise ValueError("TFDS cache is missing records")
    return count


def dataset_for_split(manifest, split, model_key, *, batch_size=BATCH_SIZE,
                      shuffle=False, shuffle_seed=None, include_indices=False):
    import tensorflow as tf

    data, version, count = tfds_source()
    if version != manifest["dataset_version"] or count != len(manifest["rows"]):
        raise ValueError("TFDS version/count differs from the frozen manifest")
    indices = [row["index"] for row in manifest["rows"] if row["split"] == split]
    if not indices:
        raise ValueError(f"Empty split {split}")
    lookup = tf.lookup.StaticHashTable(
        tf.lookup.KeyValueTensorInitializer(
            tf.constant(indices, dtype=tf.int64), tf.ones(len(indices), dtype=tf.int64)
        ),
        default_value=0,
    )
    data = data.enumerate().filter(lambda idx, _: lookup.lookup(idx) > 0)

    def preprocess(idx, item):
        image, tfds_label = item
        image = tf.image.resize(tf.cast(image, tf.float32), (IMG_SIZE, IMG_SIZE))
        if model_key == "mobilenetv2":
            image = tf.keras.applications.mobilenet_v2.preprocess_input(image)
        elif model_key == "custom_cnn":
            image = image / 255.
        else:
            raise ValueError(f"Unsupported image model: {model_key}")
        label = tf.cast(tf.equal(tfds_label, 0), tf.int32)
        return (image, label, idx) if include_indices else (image, label)

    data = data.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    if shuffle:
        data = data.shuffle(min(len(indices), 4096),
                            seed=manifest["seed"] if shuffle_seed is None else shuffle_seed,
                            reshuffle_each_iteration=True)
    return data.batch(batch_size).prefetch(tf.data.AUTOTUNE)

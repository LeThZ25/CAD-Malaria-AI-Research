"""Audit an existing TFDS malaria cache without importing TensorFlow.

This verifies TFRecord framing, example contents, PNG/JPEG decoding, labels,
and exact duplicates. It does not assign TFDS iteration indices or create a
training split; prepare_data.py does that using the TensorFlow data reader.
"""

import argparse
import hashlib
import json
import os
import struct
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from config import ARTIFACTS


def cache_directory():
    base = Path(os.environ.get("TFDS_DATA_DIR", Path.home() / "tensorflow_datasets"))
    return base / "malaria" / "1.0.0"


def cache_metadata(cache=None):
    cache = Path(cache) if cache is not None else cache_directory()
    information = json.loads((cache / "dataset_info.json").read_text(encoding="utf-8"))
    if information["name"] != "malaria" or information["version"] != "1.0.0":
        raise ValueError("Expected TFDS malaria version 1.0.0")
    split = next(s for s in information["splits"] if s["name"] == "train")
    shards = sorted(cache.glob("malaria-train.tfrecord-*-of-*"))
    expected = [int(length) for length in split["shardLengths"]]
    if len(shards) != len(expected):
        raise ValueError("Cached shard count does not match dataset_info.json")
    return information["version"], shards, expected


def _varint(data, offset):
    value = 0
    for shift in range(0, 70, 7):
        if offset >= len(data):
            raise ValueError("Truncated protobuf varint")
        byte = data[offset]
        offset += 1
        value |= (byte & 0x7f) << shift
        if byte < 128:
            return value, offset
    raise ValueError("Oversized protobuf varint")


def _fields(data):
    offset = 0
    while offset < len(data):
        tag, offset = _varint(data, offset)
        number, wire = tag >> 3, tag & 7
        if not number:
            raise ValueError("Invalid protobuf field number")
        if wire == 0:
            value, offset = _varint(data, offset)
        elif wire == 2:
            size, offset = _varint(data, offset)
            end = offset + size
            if end > len(data):
                raise ValueError("Truncated protobuf field")
            value, offset = data[offset:end], end
        elif wire in (1, 5):
            size = 8 if wire == 1 else 4
            end = offset + size
            if end > len(data):
                raise ValueError("Truncated protobuf fixed field")
            value, offset = data[offset:end], end
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire}")
        yield number, wire, value


def _decode_example(record):
    image_bytes = None
    label = None
    for number, wire, features in _fields(record):
        if number != 1 or wire != 2:
            continue
        for field, kind, entry in _fields(features):
            if field != 1 or kind != 2:
                continue
            contents = dict((n, value) for n, w, value in _fields(entry) if w == 2)
            key, feature = contents.get(1), contents.get(2)
            if key == b"image" and feature is not None:
                images = [value for n, w, message in _fields(feature)
                          if n == 1 and w == 2
                          for k, v, value in _fields(message) if k == 1 and v == 2]
                if len(images) != 1:
                    raise ValueError("Expected one image feature value")
                image_bytes = images[0]
            elif key == b"label" and feature is not None:
                labels = []
                for n, w, message in _fields(feature):
                    if n == 3 and w == 2:
                        for k, v, value in _fields(message):
                            if k == 1 and v == 0:
                                labels.append(value)
                            elif k == 1 and v == 2:
                                position = 0
                                while position < len(value):
                                    found, position = _varint(value, position)
                                    labels.append(found)
                if len(labels) != 1 or labels[0] not in (0, 1):
                    raise ValueError("Expected one binary class label")
                label = 1 - labels[0]
    if image_bytes is None or label is None:
        raise ValueError("Missing image or label in TFDS Example")
    return image_bytes, label


def _records(path):
    with path.open("rb") as stream:
        while True:
            length_bytes = stream.read(8)
            if not length_bytes:
                return
            if len(length_bytes) != 8 or len(stream.read(4)) != 4:
                raise ValueError(f"Truncated TFRecord header in {path}")
            length = struct.unpack("<Q", length_bytes)[0]
            if length > 20 * 1024 * 1024:
                raise ValueError(f"Unexpectedly large TFRecord in {path}")
            payload = stream.read(length)
            if len(payload) != length or len(stream.read(4)) != 4:
                raise ValueError(f"Truncated TFRecord payload in {path}")
            yield payload


def iter_cached_examples(cache=None):
    """Yield RGB arrays, internal labels in reproducible shard/record order."""
    _, shards, expected = cache_metadata(cache)
    for shard, required in zip(shards, expected):
        count = 0
        for record in _records(shard):
            encoded, label = _decode_example(record)
            with Image.open(BytesIO(encoded)) as original:
                if original.format not in ("PNG", "JPEG"):
                    raise ValueError("Unsupported image format in TFRecord")
                pixels = np.asarray(original.convert("RGB"), dtype=np.uint8)
            count += 1
            yield pixels, label
        if count != required:
            raise ValueError(f"Incorrect sample count in {shard.name}: {count} != {required}")


def audit_cache(cache, output):
    cache = Path(cache)
    version, shards, expected = cache_metadata(cache)

    labels = Counter()
    checksums = defaultdict(Counter)
    dimensions = Counter()
    observed = []
    for shard, expected_count in zip(shards, expected):
        count = 0
        for record in _records(shard):
            encoded, label = _decode_example(record)
            with Image.open(BytesIO(encoded)) as original:
                if original.format not in ("PNG", "JPEG"):
                    raise ValueError("Unsupported image format in TFRecord")
                pixels = np.asarray(original.convert("RGB"), dtype=np.uint8)
            digest = hashlib.sha256()
            digest.update(str(pixels.shape).encode("ascii"))
            digest.update(pixels.tobytes())
            checksums[digest.hexdigest()][label] += 1
            labels[label] += 1
            dimensions[f"{pixels.shape[0]}x{pixels.shape[1]}"] += 1
            count += 1
        observed.append(count)
        if count != expected_count:
            raise ValueError(f"Incorrect sample count in {shard.name}: {count} != {expected_count}")

    total = sum(observed)
    if total != sum(expected):
        raise ValueError("Total samples differ from TFDS metadata")
    conflicting = sum(len(by_label) > 1 for by_label in checksums.values())
    report = {
        "dataset": "tensorflow_datasets/malaria",
        "version": version,
        "cache_directory": str(cache),
        "record_count": total,
        "shard_counts": dict(zip((p.name for p in shards), observed)),
        "label_mapping": {"0": "Uninfected", "1": "Parasitized"},
        "label_counts": {str(label): labels[label] for label in (0, 1)},
        "unique_images": len(checksums),
        "exact_duplicate_groups": sum(sum(counter.values()) > 1 for counter in checksums.values()),
        "exact_duplicate_extra_images": sum(sum(counter.values()) - 1 for counter in checksums.values()),
        "conflicting_duplicate_labels": conflicting,
        "distinct_resolutions": len(dimensions),
        "validation": "TFRecord framing and decoded pixels checked; CRC32C not verified",
        "patient_grouping": "unavailable without verified patient identifiers",
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path,
                        default=cache_directory())
    parser.add_argument("--output", type=Path,
                        default=ARTIFACTS / "dataset_cache_audit.json")
    args = parser.parse_args()
    print(json.dumps(audit_cache(args.cache, args.output), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

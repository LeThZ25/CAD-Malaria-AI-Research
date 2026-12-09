"""Test the standard-library TFRecord reader on two minimal Examples."""

import json
import struct
from io import BytesIO

from PIL import Image

from audit_cached_data import audit_cache


def _varint(value):
    result = bytearray()
    while value >= 128:
        result.append((value & 127) | 128)
        value >>= 7
    result.append(value)
    return bytes(result)


def _field(number, value):
    return _varint((number << 3) | 2) + _varint(len(value)) + value


def _example(image, label):
    image_list = _field(1, image)
    label_list = _field(1, _varint(label))
    entries = []
    for key, feature in ((b"image", _field(1, image_list)),
                         (b"label", _field(3, label_list))):
        entries.append(_field(1, _field(1, key) + _field(2, feature)))
    return _field(1, b"".join(entries))


def _record(example):
    return struct.pack("<Q", len(example)) + b"\0" * 4 + example + b"\0" * 4


def test_cache_audit_counts_and_exact_duplicates(tmp_path):
    cache = tmp_path / "malaria"
    cache.mkdir()
    image = Image.new("RGB", (24, 20), "red")
    stream = BytesIO()
    image.save(stream, format="PNG")
    encoded = stream.getvalue()
    (cache / "dataset_info.json").write_text(json.dumps({
        "name": "malaria", "version": "1.0.0",
        "splits": [{"name": "train", "shardLengths": ["2"]}],
    }))
    (cache / "malaria-train.tfrecord-00000-of-00001").write_bytes(
        _record(_example(encoded, 0)) + _record(_example(encoded, 0))
    )
    report = audit_cache(cache, tmp_path / "audit.json")
    assert report["record_count"] == 2
    assert report["label_counts"] == {"0": 0, "1": 2}
    assert report["exact_duplicate_groups"] == 1
    assert report["exact_duplicate_extra_images"] == 1
    assert report["conflicting_duplicate_labels"] == 0

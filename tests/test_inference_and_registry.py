"""Input validation, binary probability contracts and checkpoint metadata."""

from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from inference import predict_probability, read_image
from model_registry import sha256_file, verify_checkpoint, write_metadata


def sample_bytes(fmt="PNG", size=(80, 60)):
    buffer = BytesIO()
    Image.new("RGB", size, (12, 120, 230)).save(buffer, format=fmt)
    return buffer.getvalue()


def test_valid_images_and_invalid_uploads():
    assert read_image(sample_bytes()).mode == "RGB"
    assert read_image(sample_bytes("JPEG")).size == (80, 60)
    for payload in (b"", b"fake PNG", sample_bytes("GIF"), sample_bytes(size=(12, 12))):
        with pytest.raises(ValueError):
            read_image(payload)


class DummyModel:
    def __init__(self, output):
        self.output = output

    def predict(self, batch, verbose=0):
        return self.output


def test_predict_probability_enforces_sigmoid_range():
    assert predict_probability(DummyModel([[.7]]), np.zeros((1, 2))) == pytest.approx([.7])
    for output in ([[1.5]], [[np.nan]], [[-.1]]):
        with pytest.raises(ValueError):
            predict_probability(DummyModel(output), np.zeros((1, 2)))


def test_checkpoint_metadata_protects_sha_split_and_labels(tmp_path):
    checkpoint = tmp_path / "custom_cnn.keras"
    checkpoint.write_bytes(b"model checkpoint for test")
    manifest = {"digest": "split-for-test", "dataset_version": "1.0.0"}
    record = write_metadata(checkpoint, name="custom_cnn", manifest=manifest,
                            source="unit test", threshold=.4)
    assert record["sha256"] == sha256_file(checkpoint)
    assert verify_checkpoint(checkpoint, manifest) == record
    with pytest.raises(ValueError, match="different/unknown split"):
        verify_checkpoint(checkpoint, {"digest": "other"})
    checkpoint.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_checkpoint(checkpoint)


def test_missing_checkpoint_or_metadata_is_explicit(tmp_path):
    path = tmp_path / "absent.keras"
    with pytest.raises(FileNotFoundError):
        verify_checkpoint(path)
    path.write_bytes(b"model")
    with pytest.raises(FileNotFoundError, match="metadata"):
        verify_checkpoint(path)

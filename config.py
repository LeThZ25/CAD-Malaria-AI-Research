"""Shared experimental settings. Positive class 1 is Parasitized."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
MANIFEST = ARTIFACTS / "split_manifest.json"
MODELS = ARTIFACTS / "models"
EVALUATION = ARTIFACTS / "evaluation"
IMG_SIZE = 128
SEED = 42
BATCH_SIZE = 32
LABELS = {0: "Uninfected", 1: "Parasitized"}
MODEL_NAMES = ("hog_knn", "hog_svm", "custom_cnn", "mobilenetv2")
LEGACY_PATHS = {
    "custom_cnn": ROOT / "custom_cnn_malaria.keras",
    "mobilenetv2": ROOT / "mobilenetv2_malaria.keras",
}
IMAGE_MAX_BYTES = 12 * 1024 * 1024

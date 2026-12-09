"""Integration coverage is enabled in a TensorFlow-compatible environment."""

import numpy as np
import pytest


tf = pytest.importorskip("tensorflow")


def test_custom_cnn_gradcam_and_preprocessing():
    from custom_cnn_model import build_custom_cnn
    from explainability_gradcam import make_gradcam_heatmap
    from inference import preprocess_rgb
    from PIL import Image

    image = Image.new("RGB", (128, 128), (250, 75, 35))
    batch, display = preprocess_rgb(image, "custom_cnn")
    assert batch.shape == (1, 128, 128, 3)
    assert display.min() >= 0 and display.max() <= 1
    assert batch.min() >= 0 and batch.max() <= 1
    model = build_custom_cnn()
    heatmap = make_gradcam_heatmap(batch, model)
    negative_heatmap = make_gradcam_heatmap(batch, model, pred_index=0)
    assert heatmap.ndim == 2
    assert np.isfinite(heatmap).all()
    assert heatmap.min() >= 0 and heatmap.max() <= 1
    assert np.isfinite(negative_heatmap).all()


def test_nested_backbone_gradcam_and_mobilenet_preprocessing():
    from PIL import Image
    from explainability_gradcam import make_gradcam_heatmap
    from inference import preprocess_rgb

    batch, _ = preprocess_rgb(Image.new("RGB", (20, 24), "white"), "mobilenetv2")
    assert batch.shape == (1, 128, 128, 3)
    assert batch.min() >= -1 and batch.max() <= 1
    backbone_input = tf.keras.Input(shape=(16, 16, 3))
    features = tf.keras.layers.Conv2D(4, 3, activation="relu", name="target_conv")(
        backbone_input
    )
    backbone = tf.keras.Model(backbone_input, features, name="backbone")
    image_input = tf.keras.Input(shape=(16, 16, 3))
    output = backbone(image_input)
    output = tf.keras.layers.GlobalAveragePooling2D()(output)
    output = tf.keras.layers.Dense(1, activation="sigmoid")(output)
    model = tf.keras.Model(image_input, output)
    heatmap = make_gradcam_heatmap(np.ones((1, 16, 16, 3), dtype="float32"), model)
    assert heatmap.shape == (14, 14)
    assert np.isfinite(heatmap).all()


@pytest.mark.parametrize("name", ["custom_cnn", "mobilenetv2"])
def test_colab_checkpoint_on_original_examples(name):
    from config import MODELS, ROOT
    from explainability_gradcam import make_gradcam_heatmap
    from inference import load_keras_model, predict_probability, preprocess_rgb, read_image

    checkpoint = MODELS / f"{name}.keras"
    if not checkpoint.is_file():
        pytest.skip("Colab checkpoint is absent")
    model = load_keras_model(checkpoint)
    samples = sorted((ROOT / "samples").glob("*_sample_*.png"))
    assert len(samples) >= 6
    for path in samples:
        batch, _ = preprocess_rgb(read_image(path.read_bytes()), name)
        score = predict_probability(model, batch)
        assert score.shape == (1,)
        for class_index in (0, 1):
            heatmap = make_gradcam_heatmap(batch, model, pred_index=class_index)
            assert heatmap.ndim == 2
            assert np.isfinite(heatmap).all()
            assert 0 <= heatmap.min() <= heatmap.max() <= 1

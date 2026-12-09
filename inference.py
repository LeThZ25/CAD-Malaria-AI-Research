"""Identical preprocessor and probability semantics for evaluation and Streamlit."""

from io import BytesIO

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from config import IMAGE_MAX_BYTES, IMG_SIZE


def read_image(payload):
    if not 0 < len(payload) <= IMAGE_MAX_BYTES:
        raise ValueError("Image must be between 1 byte and 12 MiB")
    try:
        with Image.open(BytesIO(payload)) as source:
            if source.format not in ("PNG", "JPEG"):
                raise ValueError("Only PNG and JPEG images are supported")
            width, height = source.size
            if not (16 <= width <= 4096 and 16 <= height <= 4096):
                raise ValueError("Image dimensions must be between 16 and 4096 pixels")
            image = ImageOps.exif_transpose(source).convert("RGB")
            image.load()
            return image
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError("File is not a valid PNG/JPEG image") from error


def preprocess_rgb(image, name):
    import tensorflow as tf

    pixels = np.asarray(image.convert("RGB"), dtype=np.uint8)
    resized = tf.image.resize(tf.cast(pixels, tf.float32), (IMG_SIZE, IMG_SIZE))
    if name == "custom_cnn":
        tensor = resized / 255.
    elif name == "mobilenetv2":
        tensor = tf.keras.applications.mobilenet_v2.preprocess_input(resized)
    else:
        raise ValueError(f"Unsupported model {name}")
    batch = tf.expand_dims(tensor, 0).numpy()
    display = np.clip(resized.numpy() / 255., 0, 1)
    return batch, display


def load_keras_model(path):
    import tensorflow as tf

    model = tf.keras.models.load_model(path, compile=False)
    if tuple(model.input_shape[1:]) != (IMG_SIZE, IMG_SIZE, 3):
        raise ValueError(f"Incompatible image input shape {model.input_shape}")
    if tuple(model.output_shape[1:]) != (1,):
        raise ValueError(f"Expected binary sigmoid output, got {model.output_shape}")
    return model


def predict_probability(model, batch):
    result = np.asarray(model.predict(batch, verbose=0), dtype=np.float64).reshape(-1)
    if not np.isfinite(result).all() or ((result < 0) | (result > 1)).any():
        raise ValueError("Model output must be finite probabilities in [0,1]")
    return result

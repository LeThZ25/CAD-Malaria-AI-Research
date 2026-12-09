"""Gradient-weighted activation maps for flat CNNs and nested MobileNetV2.

Feature attribution is a visualization of model influence, not lesion localization.
"""

import numpy as np


def find_last_conv_layer(model):
    import tensorflow as tf

    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.Model):
            for inner in reversed(layer.layers):
                if isinstance(inner, tf.keras.layers.Conv2D):
                    return inner.name, layer.name
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name, None
    raise ValueError("No Conv2D layer available for Grad-CAM")


def _sequential_probe(model, target):
    """Build a symbolic gradient path reusing a loaded Sequential's weights.

    Keras 3 can restore a callable Sequential model whose ``model.output``
    property is unavailable. Reconnecting existing layers also works for
    fresh models without changing their learned parameters.
    """
    import tensorflow as tf

    inputs = tf.keras.Input(shape=tuple(model.input_shape[1:]))
    current = inputs
    activation = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.InputLayer):
            continue
        current = layer(current, training=False)
        if layer is target:
            activation = current
    if activation is None:
        raise ValueError("Target convolution was not called in Sequential model")
    return tf.keras.Model(inputs, [activation, current])


def make_gradcam_heatmap(img_array, model, last_conv_layer_name=None, pred_index=None):
    """Return finite [0,1] heatmap of predicted class (or requested 0/1 class)."""
    import tensorflow as tf

    image = tf.convert_to_tensor(img_array, dtype=tf.float32)
    if image.shape.rank != 4 or image.shape[0] != 1:
        raise ValueError("Grad-CAM requires exactly one RGB image batch")
    if pred_index not in (None, 0, 1):
        raise ValueError("For binary sigmoid use pred_index 0 or 1")

    auto_conv, _ = find_last_conv_layer(model)
    name = last_conv_layer_name or auto_conv
    parent = None
    target = None
    for layer in model.layers:
        if layer.name == name and isinstance(layer, tf.keras.layers.Conv2D):
            target = layer
            break
        if isinstance(layer, tf.keras.Model):
            try:
                candidate = layer.get_layer(name)
            except ValueError:
                continue
            if isinstance(candidate, tf.keras.layers.Conv2D):
                target, parent = candidate, layer
                break
    if target is None:
        raise ValueError(f"No Conv2D layer named {name!r} in this model")

    if parent is None and isinstance(model, tf.keras.Sequential):
        probe = _sequential_probe(model, target)
    elif parent is None:
        probe = tf.keras.Model(model.inputs, [target.output, model.output])
    else:
        probe = tf.keras.Model(parent.inputs, [target.output, parent.output])

    with tf.GradientTape() as tape:
        if parent is None:
            activations, output = probe(image, training=False)
        else:
            current = image
            activations = None
            for layer in model.layers:
                if isinstance(layer, tf.keras.layers.InputLayer):
                    continue
                if layer is parent:
                    activations, current = probe(current, training=False)
                else:
                    current = layer(current, training=False)
            output = current
            # Catch unsupported nonsequential skip connections instead of showing a false map.

        # A gradient map must describe the exact prediction shown by the app.
        reference = model(image, training=False)
        tf.debugging.assert_near(output, reference, atol=1e-5, rtol=1e-4)

        positive = tf.reshape(output, (-1,))[0]
        if pred_index is None:
            class_index = int(positive.numpy() >= .5)
        else:
            class_index = pred_index
        objective = positive if class_index == 1 else 1. - positive
    gradients = tape.gradient(objective, activations)
    if gradients is None:
        raise ValueError("No gradient from output to the selected convolution")
    weights = tf.reduce_mean(gradients, axis=(1, 2), keepdims=True)
    heatmap = tf.reduce_sum(weights * activations, axis=-1)[0]
    heatmap = tf.nn.relu(heatmap)
    heatmap = tf.math.divide_no_nan(heatmap, tf.reduce_max(heatmap))
    result = heatmap.numpy()
    if result.ndim != 2 or not np.isfinite(result).all():
        raise ValueError("Grad-CAM generated an invalid heatmap")
    return np.clip(result, 0, 1)


def overlay_gradcam(image, heatmap, alpha=.45):
    """Produce RGB uint8 overlay and colored heatmap for display."""
    from PIL import Image
    import matplotlib

    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")
    raw = np.asarray(image)
    if raw.ndim != 3 or raw.shape[2] != 3:
        raise ValueError("RGB image required for Grad-CAM overlay")
    if raw.dtype != np.uint8:
        raw = np.uint8(np.clip(raw * 255 if raw.max() <= 1 else raw, 0, 255))
    heat = np.asarray(heatmap, dtype=float)
    if heat.ndim != 2 or not np.isfinite(heat).all():
        raise ValueError("Heatmap must be finite and two-dimensional")
    gray = Image.fromarray(np.uint8(np.clip(heat, 0, 1) * 255))
    resized = np.asarray(gray.resize((raw.shape[1], raw.shape[0]), Image.Resampling.BILINEAR))
    colored = np.uint8(matplotlib.colormaps["jet"](resized / 255.)[:, :, :3] * 255)
    overlay = np.uint8(np.clip(alpha * colored + (1. - alpha) * raw, 0, 255))
    return overlay, colored

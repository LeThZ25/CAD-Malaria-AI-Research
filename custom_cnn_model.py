"""Trainable three-block CNN with image augmentation inside the model."""

from config import IMG_SIZE


def build_custom_cnn(*, seed=42):
    import tensorflow as tf

    layers = tf.keras.layers
    model = tf.keras.Sequential([
        layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
        layers.RandomFlip("horizontal_and_vertical", seed=seed),
        layers.RandomRotation(.1, fill_mode="reflect", seed=seed),
        layers.Conv2D(32, 3, activation="relu", padding="same", name="block1_conv"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu", padding="same", name="block2_conv"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Conv2D(128, 3, activation="relu", padding="same", name="block3_conv"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.GlobalAveragePooling2D(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(.4),
        layers.Dense(1, activation="sigmoid"),
    ], name="Custom_3Block_CNN")
    return model

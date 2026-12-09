"""Reproducible CNN and two-stage MobileNetV2 experiments on frozen splits."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from config import BATCH_SIZE, MODELS, SEED
from custom_cnn_model import build_custom_cnn
from data_loader import check_source, dataset_for_split, load_manifest
from evaluation_metrics import metric_values, select_threshold
from inference import predict_probability
from model_registry import write_metadata


def _compile(model, learning_rate):
    import tensorflow as tf

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.Precision(name="precision"),
        ],
    )


def _callbacks(path):
    import tensorflow as tf

    return [
        tf.keras.callbacks.ModelCheckpoint(path, monitor="val_loss", save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=2, factor=.5),
    ]


def _mobilenet(seed):
    import tensorflow as tf

    inputs = tf.keras.Input(shape=(128, 128, 3))
    augment = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal_and_vertical", seed=seed),
        tf.keras.layers.RandomRotation(.1, seed=seed),
    ], name="augmentation")
    base = tf.keras.applications.MobileNetV2(
        include_top=False, weights="imagenet", input_shape=(128, 128, 3)
    )
    base.trainable = False
    x = augment(inputs)
    x = base(x, training=False)  # BatchNorm keeps population statistics while fine-tuning.
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(.3)(x)
    output = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    return tf.keras.Model(inputs, output, name="MobileNetV2_Malaria")


def _evaluate_validation(path, name, manifest, batch_size):
    import tensorflow as tf

    model = tf.keras.models.load_model(path, compile=False)
    labels, scores = [], []
    for images, true in dataset_for_split(manifest, "validation", name, batch_size=batch_size):
        labels.extend(true.numpy().tolist())
        scores.extend(predict_probability(model, images).tolist())
    cutoff = select_threshold(labels, scores)
    return cutoff, metric_values(labels, scores, cutoff)


def train_one(name, manifest, seed, *, cnn_epochs, head_epochs, fine_epochs, batch_size):
    import tensorflow as tf

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    training = dataset_for_split(manifest, "train", name, batch_size=batch_size,
                                 shuffle=True, shuffle_seed=seed)
    validation = dataset_for_split(manifest, "validation", name, batch_size=batch_size)
    MODELS.mkdir(parents=True, exist_ok=True)
    candidate = MODELS / f"{name}_seed{seed}.keras"
    histories = {}
    if name == "custom_cnn":
        model = build_custom_cnn(seed=seed)
        _compile(model, 1e-3)
        history = model.fit(
            training, validation_data=validation, epochs=cnn_epochs,
            callbacks=_callbacks(candidate), verbose=2,
        )
        histories["cnn"] = history.history
        best_loss = min(history.history["val_loss"])
        stage = "cnn"
    else:
        head_path = MODELS / f"mobilenetv2_seed{seed}_head.keras"
        model = _mobilenet(seed)
        _compile(model, 1e-3)
        head = model.fit(
            training, validation_data=validation, epochs=head_epochs,
            callbacks=_callbacks(head_path), verbose=2,
        )
        histories["head"] = head.history
        best_loss = min(head.history["val_loss"])
        stage = "head"
        model = tf.keras.models.load_model(head_path, compile=False)
        base = next(layer for layer in model.layers if layer.name.lower().startswith("mobilenetv2"))
        base.trainable = True
        for layer in base.layers[:-30]:
            layer.trainable = False
        for layer in base.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False
        _compile(model, 1e-5)
        fine = model.fit(
            training, validation_data=validation, epochs=fine_epochs,
            callbacks=_callbacks(candidate), verbose=2,
        )
        histories["fine_tune"] = fine.history
        if min(fine.history["val_loss"]) >= best_loss:
            shutil.copyfile(head_path, candidate)
        else:
            best_loss = min(fine.history["val_loss"])
            stage = "fine_tune"
    threshold, validation_metrics = _evaluate_validation(candidate, name, manifest, batch_size)
    training_info = {
        "seed": seed, "stage": stage, "selection_metric": "minimum validation loss",
        "validation_loss": float(best_loss), "validation_metrics": validation_metrics,
        "augmentation_seed": seed, "shuffle_seed": seed,
        "augmentation": "RandomFlip horizontal/vertical; RandomRotation factor 0.1",
        "optimizer": "Adam",
        "learning_rates": {"custom_cnn": 1e-3, "head": 1e-3, "fine_tune": 1e-5},
        "fine_tune_last_layers": 30 if name == "mobilenetv2" else None,
        "batch_normalization": "frozen in fine-tuning" if name == "mobilenetv2" else "trainable",
        "epochs_requested": {
            "cnn": cnn_epochs, "head": head_epochs, "fine_tune": fine_epochs,
        },
        "batch_size": batch_size,
    }
    write_metadata(candidate, name=name, manifest=manifest,
                   source="train_models.py", threshold=threshold, training=training_info)
    (MODELS / f"{name}_seed{seed}_history.json").write_text(
        json.dumps(histories, indent=2) + "\n", encoding="utf-8"
    )
    print(f"{name} seed={seed} selected={stage} val_loss={best_loss:.5f}, F1={validation_metrics['f1']:.4f}")
    return candidate, best_loss, training_info, threshold


def train_seeds(name, *, seeds=(SEED,), cnn_epochs=20, head_epochs=8,
                fine_epochs=12, batch_size=BATCH_SIZE):
    manifest = load_manifest()
    check_source(manifest, hash_check=True)
    results = []
    for seed in seeds:
        results.append(train_one(
            name, manifest, seed, cnn_epochs=cnn_epochs, head_epochs=head_epochs,
            fine_epochs=fine_epochs, batch_size=batch_size,
        ))
    selected, loss, info, threshold = min(results, key=lambda result: result[1])
    destination = MODELS / f"{name}.keras"
    shutil.copyfile(selected, destination)
    info = dict(info, candidate_seeds=list(seeds), candidate_validation_losses={
        str(r[2]["seed"]): r[1] for r in results
    })
    write_metadata(destination, name=name, manifest=manifest, source=str(selected),
                   threshold=threshold, training=info)
    print(f"Selected {destination} using validation loss {loss:.5f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("custom_cnn", "mobilenetv2", "both"), default="both")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--cnn-epochs", type=int, default=20)
    parser.add_argument("--head-epochs", type=int, default=8)
    parser.add_argument("--fine-epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()
    models = ("custom_cnn", "mobilenetv2") if args.model == "both" else (args.model,)
    for name in models:
        train_seeds(name, seeds=args.seeds, cnn_epochs=args.cnn_epochs,
                    head_epochs=args.head_epochs, fine_epochs=args.fine_epochs,
                    batch_size=args.batch_size)


if __name__ == "__main__":
    main()

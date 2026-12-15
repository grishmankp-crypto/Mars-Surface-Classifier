"""Phase 1: 3-stage EfficientNetB3 transfer learning & fine-tuning CLI."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight

from src.config import ARTIFACTS_DIR, DEFAULT_MODEL_FILENAME, MODELS_DIR, save_model_metadata
from src.data import load_images_and_labels
from src.model import build_efficientnet_classifier


def _make_dataset(images: np.ndarray, one_hot: np.ndarray, batch_size: int, shuffle: bool = False):
    ds = tf.data.Dataset.from_tensor_slices((images, one_hot))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(images), seed=42)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def train_pipeline(
    data_dir: Path,
    output_dir: Path = MODELS_DIR,
    artifacts_dir: Path = ARTIFACTS_DIR,
    batch_size: int = 16,
    epochs_stage1: int = 15,
    epochs_stage2: int = 25,
    epochs_stage3: int = 40,
) -> None:
    """Train EfficientNetB3 across 3 progressive fine-tuning stages.

    Note: Uses ``input_scale="0_255"`` so EfficientNetB3's internal
    ``Rescaling(1/255)`` layer receives pixel values in ``[0, 255]``.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    train_imgs, train_lbls, _ = load_images_and_labels(
        data_dir / "train", input_scale="0_255", augment=True
    )
    val_imgs, val_lbls, _ = load_images_and_labels(data_dir / "val", input_scale="0_255")
    test_imgs, test_lbls, _ = load_images_and_labels(data_dir / "test", input_scale="0_255")

    encoder = LabelEncoder()
    train_enc = encoder.fit_transform(train_lbls)
    val_enc = encoder.transform(val_lbls)
    test_enc = encoder.transform(test_lbls)

    class_names = [str(c) for c in encoder.classes_]
    num_classes = len(class_names)

    with (artifacts_dir / "label_encoder.pkl").open("wb") as f:
        pickle.dump(encoder, f)
    save_model_metadata(class_names=class_names, input_scale="0_255", out_dir=artifacts_dir)

    train_oh = tf.keras.utils.to_categorical(train_enc, num_classes)
    val_oh = tf.keras.utils.to_categorical(val_enc, num_classes)
    test_oh = tf.keras.utils.to_categorical(test_enc, num_classes)

    weights = compute_class_weight("balanced", classes=np.unique(train_enc), y=train_enc)
    class_weights = dict(enumerate(weights))

    train_ds = _make_dataset(train_imgs, train_oh, batch_size=batch_size, shuffle=True)
    val_ds = _make_dataset(val_imgs, val_oh, batch_size=batch_size)
    test_ds = _make_dataset(test_imgs, test_oh, batch_size=batch_size)

    model, base_model = build_efficientnet_classifier(num_classes)
    ckpt_path = output_dir / "best_model_checkpoint.keras"

    # Stage 1: head only
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    h1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs_stage1,
        class_weight=class_weights,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6),
        ],
    )

    # Stage 2: top 100 layers
    base_model.trainable = True
    for layer in base_model.layers[:-100]:
        layer.trainable = False
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    h2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs_stage2,
        class_weight=class_weights,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=7, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=4, min_lr=1e-7),
            tf.keras.callbacks.ModelCheckpoint(ckpt_path, save_best_only=True),
        ],
    )

    # Stage 3: top 250 layers
    base_model.trainable = True
    for layer in base_model.layers[:-250]:
        layer.trainable = False
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=2e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    h3 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs_stage3,
        class_weight=class_weights,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=5, min_lr=1e-7),
            tf.keras.callbacks.ModelCheckpoint(ckpt_path, save_best_only=True),
        ],
    )

    test_loss, test_acc = model.evaluate(test_ds, verbose=1)
    print(f"Final Test Accuracy: {test_acc * 100:.2f}% | Test Loss: {test_loss:.4f}")

    save_path = output_dir / DEFAULT_MODEL_FILENAME
    model.save(save_path)
    print(f"Saved trained model to {save_path}")

    acc = h1.history["accuracy"] + h2.history["accuracy"] + h3.history["accuracy"]
    val_acc = h1.history["val_accuracy"] + h2.history["val_accuracy"] + h3.history["val_accuracy"]
    loss = h1.history["loss"] + h2.history["loss"] + h3.history["loss"]
    val_loss = h1.history["val_loss"] + h2.history["val_loss"] + h3.history["val_loss"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(acc, label="Train Acc")
    axes[0].plot(val_acc, label="Val Acc")
    axes[0].set_title("Accuracy")
    axes[0].legend()
    axes[1].plot(loss, label="Train Loss")
    axes[1].plot(val_loss, label="Val Loss")
    axes[1].set_title("Loss")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(artifacts_dir / "phase1_training_curves.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MaRS EfficientNetB3 terrain classifier.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory with train/, val/, test/ folders.")
    parser.add_argument("--output-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    train_pipeline(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        artifacts_dir=args.artifacts_dir,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()

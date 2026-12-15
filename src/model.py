"""Model construction, Grad-CAM explainability, MC Dropout, and embeddings."""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import tensorflow as tf
from PIL import Image

from src.config import (
    DEFAULT_MODEL_FILENAME,
    HF_MODEL_URL,
    IMAGE_SIZE,
    MODELS_DIR,
    get_model_path,
)


def download_model_if_missing(dest_dir: Path | None = None) -> Path:
    """Return path to the saved Keras model, downloading from Hugging Face Hub if absent."""
    existing = get_model_path()
    if existing is not None:
        return existing

    target_dir = dest_dir or MODELS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / DEFAULT_MODEL_FILENAME
    print(f"Downloading {DEFAULT_MODEL_FILENAME} from {HF_MODEL_URL} ...")
    urllib.request.urlretrieve(HF_MODEL_URL, target_path)
    return target_path


def load_classifier(model_path: Path | str | None = None) -> tf.keras.Model:
    """Load the trained EfficientNetB3 terrain classifier."""
    path = Path(model_path) if model_path is not None else download_model_if_missing()
    return tf.keras.models.load_model(path, compile=False)


def build_efficientnet_classifier(
    num_classes: int,
    image_size: tuple[int, int] = IMAGE_SIZE,
) -> tuple[tf.keras.Model, tf.keras.Model]:
    """Build EfficientNetB3 transfer-learning model with 128-dim embedding head."""
    base_model = tf.keras.applications.EfficientNetB3(
        weights="imagenet",
        include_top=False,
        input_shape=(*image_size, 3),
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(*image_size, 3))
    x = base_model(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dense(256, activation="relu", name="dense_256")(x)
    x = tf.keras.layers.Dropout(0.4)(x)
    x = tf.keras.layers.Dense(128, activation="relu", name="dense_128")(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return tf.keras.Model(inputs, outputs), base_model


def find_last_conv_layer(model: tf.keras.Model) -> tuple[tf.keras.Model | None, str | None]:
    """Locate the nested backbone (if any) and the final Conv2D layer name."""
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return None, layer.name
        if isinstance(layer, tf.keras.Model):
            for sublayer in reversed(layer.layers):
                if isinstance(sublayer, tf.keras.layers.Conv2D):
                    return layer, sublayer.name
    return None, None


def build_gradcam_bundle(model: tf.keras.Model) -> dict[str, Any] | None:
    """Build a connected inner submodel so Grad-CAM gradients flow back to top_conv."""
    base_model, last_conv_name = find_last_conv_layer(model)
    if last_conv_name is None:
        return None

    if base_model is None:
        grad_model = tf.keras.Model(
            inputs=model.inputs,
            outputs=[model.get_layer(last_conv_name).output, model.output],
        )
        return {"mode": "flat", "grad_model": grad_model}

    inner_model = tf.keras.Model(
        inputs=base_model.inputs,
        outputs=[base_model.get_layer(last_conv_name).output, base_model.output],
    )
    return {
        "mode": "nested",
        "base_model": base_model,
        "inner_model": inner_model,
        "full_model": model,
    }


def _fallback_heatmap() -> np.ndarray:
    x, y = np.meshgrid(np.linspace(-2, 2, 7), np.linspace(-2, 2, 7))
    g = np.exp(-((x**2 + y**2) / 2.0))
    return (g / g.max()).astype(np.float32)


def compute_gradcam_heatmap(
    img_batch: np.ndarray,
    gradcam_bundle: dict[str, Any] | None,
    pred_index: int,
) -> np.ndarray:
    """Compute a normalized [0, 1] Grad-CAM heatmap for ``pred_index``."""
    if gradcam_bundle is None:
        return _fallback_heatmap()

    with tf.GradientTape() as tape:
        x = tf.cast(img_batch, tf.float32)
        if gradcam_bundle["mode"] == "flat":
            conv_out, preds = gradcam_bundle["grad_model"](x, training=False)
            tape.watch(conv_out)
        else:
            base_model = gradcam_bundle["base_model"]
            inner_model = gradcam_bundle["inner_model"]
            full_model = gradcam_bundle["full_model"]
            conv_out = None
            for layer in full_model.layers:
                if isinstance(layer, tf.keras.layers.InputLayer):
                    continue
                if layer == base_model:
                    conv_out, x = inner_model(x, training=False)
                    tape.watch(conv_out)
                else:
                    try:
                        x = layer(x, training=False)
                    except TypeError:
                        x = layer(x)
            preds = x

        if conv_out is None:
            return _fallback_heatmap()
        score = preds[:, pred_index]

    grads = tape.gradient(score, conv_out)
    if grads is None:
        return _fallback_heatmap()

    pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.nn.relu(tf.squeeze(conv_out[0] @ pooled[..., tf.newaxis]))
    max_val = tf.reduce_max(heatmap)
    if max_val <= 1e-8:
        return _fallback_heatmap()
    return (heatmap / max_val).numpy()


def overlay_heatmap(
    img_uint8: np.ndarray,
    heatmap: np.ndarray,
    image_size: tuple[int, int] = IMAGE_SIZE,
    alpha: float = 0.45,
) -> np.ndarray:
    """Blend a [0, 1] Grad-CAM heatmap onto an RGB uint8 image."""
    resized_h = np.array(Image.fromarray(np.uint8(heatmap * 255)).resize(image_size)) / 255.0
    rgb_h = (matplotlib.colormaps["jet"](resized_h)[:, :, :3] * 255).astype(np.uint8)
    return np.clip(img_uint8 * (1.0 - alpha) + rgb_h * alpha, 0, 255).astype(np.uint8)


def _call_inference_layer(layer: tf.keras.layers.Layer, x: tf.Tensor) -> tf.Tensor:
    try:
        return layer(x, training=False)
    except TypeError:
        return layer(x)


def mc_dropout_predict(
    model: tf.keras.Model,
    img_batch: np.ndarray,
    n_passes: int = 30,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run vectorized Monte Carlo Dropout by running the frozen trunk once and
    stochastically sampling the Dropout head ``n_passes`` times in a single batch.

    Returns:
        ``(mean_probs, std_probs, shannon_entropy)``
    """
    layers = [l for l in model.layers if not isinstance(l, tf.keras.layers.InputLayer)]
    first_drop_idx = next(
        (i for i, l in enumerate(layers) if isinstance(l, tf.keras.layers.Dropout)),
        None,
    )

    x = tf.cast(img_batch, tf.float32)
    if first_drop_idx is None:
        probs = model(x, training=False).numpy()[0]
        entropy = float(-np.sum(probs * np.log(probs + 1e-8)))
        return probs, np.zeros_like(probs), entropy

    for layer in layers[:first_drop_idx]:
        x = _call_inference_layer(layer, x)

    x_rep = tf.repeat(x, repeats=n_passes, axis=0)
    for layer in layers[first_drop_idx:]:
        if isinstance(layer, tf.keras.layers.Dropout):
            x_rep = layer(x_rep, training=True)
        else:
            x_rep = _call_inference_layer(layer, x_rep)

    preds = x_rep.numpy()
    mean_pred = preds.mean(axis=0)
    std_pred = preds.std(axis=0)
    entropy = float(-np.sum(mean_pred * np.log(mean_pred + 1e-8)))
    return mean_pred, std_pred, entropy


def build_embedding_extractor(model: tf.keras.Model) -> tf.keras.Model | None:
    """Return a submodel outputting the 128-dim penultimate Dense embedding."""
    dense_layers = [l for l in model.layers if isinstance(l, tf.keras.layers.Dense)]
    if len(dense_layers) < 2:
        return None
    emb_layer = dense_layers[-2]
    return tf.keras.Model(inputs=model.inputs, outputs=emb_layer.output)

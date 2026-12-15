"""Gradio web application for MaRS — Mars Surface Sediment Classifier."""

from __future__ import annotations

import inspect
import os
import warnings
from pathlib import Path

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.config import ARTIFACTS_DIR, load_model_metadata
from src.data import preprocess_pil_image
from src.model import (
    build_embedding_extractor,
    build_gradcam_bundle,
    compute_gradcam_heatmap,
    load_classifier,
    mc_dropout_predict,
    overlay_heatmap,
)

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# INITIALIZATION
# ─────────────────────────────────────────────────────────────────────────────
metadata = load_model_metadata()
CLASS_NAMES: list[str] = metadata["class_names"]
INPUT_SCALE: str = metadata["input_scale"]
IMAGE_SIZE: tuple[int, int] = metadata["image_size"]
NUM_CLASSES: int = len(CLASS_NAMES)

model = None
grad_bundle = None
embedding_extractor = None
prototypes_bundle = None
init_error: str | None = None

try:
    model = load_classifier()
    grad_bundle = build_gradcam_bundle(model)
    embedding_extractor = build_embedding_extractor(model)

    proto_path = ARTIFACTS_DIR / "prototypes.npz"
    if proto_path.exists() and embedding_extractor is not None:
        npz = np.load(proto_path)
        prototypes_bundle = {
            "proto_matrix": npz["proto_matrix"],
            "dist_min": float(npz["dist_min"][0]),
            "dist_max": float(npz["dist_max"][0]),
        }
    print(f"MaRS initialized — classes={CLASS_NAMES}, input_scale={INPUT_SCALE}, gradcam={grad_bundle is not None}")
except Exception as exc:
    init_error = str(exc)
    print(f"Initialization failed: {init_error}")


def _empty_plot(message: str):
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=11)
    ax.axis("off")
    return fig


def _error_outputs(message: str):
    dummy = Image.new("RGB", IMAGE_SIZE, (60, 0, 0))
    return message, dummy, _empty_plot("Error"), "Error", "Error"


def _compute_anomaly(
    img_batch: np.ndarray,
    confidence: float,
    entropy: float,
    max_entropy: float,
) -> tuple[float, bool, str]:
    """Compute OOD anomaly score using saved prototypes if available, else MC entropy."""
    if prototypes_bundle is not None and embedding_extractor is not None:
        emb = embedding_extractor.predict(img_batch, verbose=0)[0]
        diffs = prototypes_bundle["proto_matrix"] - emb[np.newaxis, :]
        min_dist = float(np.linalg.norm(diffs, axis=1).min())
        span = prototypes_bundle["dist_max"] - prototypes_bundle["dist_min"] + 1e-8
        score = float(np.clip((min_dist - prototypes_bundle["dist_min"]) / span, 0.0, 1.0))
        return score, score > 0.70, "Prototype Euclidean Distance"

    score = float(np.clip(1.0 - (confidence / 100.0) + (entropy / max_entropy) * 0.3, 0.0, 1.0))
    return score, score > 0.65, "MC Entropy + Confidence"


def analyze_mars_image(pil_image: Image.Image | None, mc_passes: int = 25):
    """Run terrain classification, vectorized MC Dropout uncertainty, Grad-CAM, and OOD check."""
    if init_error is not None or model is None:
        return _error_outputs(f"Model failed to load:\n{init_error}")

    if pil_image is None:
        dummy = Image.new("RGB", IMAGE_SIZE, (30, 30, 30))
        return "Please upload an image first.", dummy, _empty_plot("Upload an image"), "N/A", "N/A"

    try:
        img_uint8, img_batch = preprocess_pil_image(
            pil_image, image_size=IMAGE_SIZE, input_scale=INPUT_SCALE
        )

        # Vectorized Monte Carlo Dropout forward passes
        mean_preds, std_preds, entropy = mc_dropout_predict(model, img_batch, n_passes=int(mc_passes))
        pred_idx = int(np.argmax(mean_preds))
        pred_class = CLASS_NAMES[pred_idx]
        confidence = float(mean_preds[pred_idx]) * 100.0
        epistemic_std = float(std_preds[pred_idx]) * 100.0

        max_entropy = float(np.log(NUM_CLASSES))
        uncertainty_pct = float(np.clip(entropy / max_entropy, 0.0, 1.0)) * 100.0

        anomaly_score, is_anomaly, anomaly_method = _compute_anomaly(
            img_batch, confidence, entropy, max_entropy
        )

        # True connected Grad-CAM heatmap
        heatmap = compute_gradcam_heatmap(img_batch, grad_bundle, pred_idx)
        overlay_pil = Image.fromarray(overlay_heatmap(img_uint8, heatmap, image_size=IMAGE_SIZE))

        # Probability bar chart
        top_n = min(NUM_CLASSES, 6)
        sorted_idx = np.argsort(mean_preds)[::-1][:top_n]
        top_cls = [CLASS_NAMES[i] for i in sorted_idx]
        top_conf = [float(mean_preds[i]) * 100.0 for i in sorted_idx]

        fig, ax = plt.subplots(figsize=(6, max(3, top_n * 0.6)))
        bar_cols = ["#e74c3c" if c == pred_class else "#3498db" for c in top_cls]
        bars = ax.barh(top_cls[::-1], top_conf[::-1], color=bar_cols[::-1])
        ax.set_xlim(0, 110)
        ax.set_title("MC Dropout Class Probabilities", fontsize=11)
        for bar, val in zip(bars, top_conf[::-1]):
            ax.text(val + 1, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()

        level = "HIGH" if uncertainty_pct > 50 else "MEDIUM" if uncertainty_pct > 25 else "LOW"
        pred_text = (
            f"**Predicted Terrain:** {pred_class.upper()}\n\n"
            f"**MC Mean Confidence:** {confidence:.1f}% (±{epistemic_std:.1f}%)\n\n"
            f"**Predictive Uncertainty:** {uncertainty_pct:.1f}% ({level})"
        )
        unc_text = (
            f"MC Passes: {int(mc_passes)} | Shannon Entropy: {entropy:.4f}\n"
            f"Epistemic Std (top class): ±{epistemic_std:.2f}% | Level: {level}"
        )
        anom_text = (
            f"ANOMALY FLAGGED (score: {anomaly_score:.3f} | {anomaly_method})"
            if is_anomaly
            else f"Within known distribution (score: {anomaly_score:.3f} | {anomaly_method})"
        )
        return pred_text, overlay_pil, fig, unc_text, anom_text

    except Exception as exc:
        return _error_outputs(f"Runtime error: {exc}")
    finally:
        plt.close("all")


def build_demo() -> tuple[gr.Blocks, gr.themes.Theme]:
    """Construct the Gradio interface."""
    theme = gr.themes.Soft(primary_hue="red")
    blocks_kwargs: dict = {"title": "MaRS — Mars Surface Classifier"}
    if "theme" not in inspect.signature(gr.Blocks.launch).parameters:
        blocks_kwargs["theme"] = theme

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.Markdown("# MaRS — Mars Surface Sediment Classifier")
        gr.Markdown(
            "**IRC 2025 (17th Place International) & ERC 2025 (2nd Place)**  \n"
            "Upload a Mars rover surface image to run EfficientNetB3 classification, "
            "Grad-CAM spatial explainability, Monte Carlo Dropout uncertainty, and OOD anomaly checks."
        )

        with gr.Row():
            with gr.Column(scale=1):
                input_image = gr.Image(type="pil", label="Upload Mars Surface Image", height=280)
                mc_slider = gr.Slider(
                    minimum=5, maximum=50, value=25, step=5, label="MC Dropout Passes"
                )
                analyze_btn = gr.Button("Analyze Surface", variant="primary", size="lg")
                gr.Markdown(f"**Terrain classes:** {', '.join(CLASS_NAMES)}")

            with gr.Column(scale=2):
                prediction_out = gr.Markdown(label="Prediction")
                with gr.Row():
                    gradcam_out = gr.Image(
                        type="pil", label="Grad-CAM (red = high attention)", height=224
                    )
                    confidence_plot = gr.Plot(label="Class Probabilities")
                with gr.Row():
                    uncertainty_out = gr.Textbox(
                        label="MC Dropout Uncertainty (Shannon Entropy)", lines=2
                    )
                    anomaly_out = gr.Textbox(label="Anomaly / OOD Detection", lines=2)

        analyze_btn.click(
            fn=analyze_mars_image,
            inputs=[input_image, mc_slider],
            outputs=[prediction_out, gradcam_out, confidence_plot, uncertainty_out, anomaly_out],
        )
        input_image.upload(
            fn=analyze_mars_image,
            inputs=[input_image, mc_slider],
            outputs=[prediction_out, gradcam_out, confidence_plot, uncertainty_out, anomaly_out],
        )

        gr.Markdown(
            """
---
| Component | Method |
|---|---|
| Classification | EfficientNetB3 fine-tuned via 3-stage transfer learning |
| Explainability | Connected Grad-CAM over `top_conv` feature maps |
| Uncertainty | Vectorized Monte Carlo Dropout + Shannon predictive entropy |
| Anomaly detection | Prototypical distance (when prototypes loaded) / MC entropy score |
"""
        )
    return demo, theme


demo, app_theme = build_demo()

if __name__ == "__main__":
    launch_kwargs: dict = {
        "server_name": os.getenv("GRADIO_SERVER_NAME", "0.0.0.0"),
        "server_port": int(os.getenv("PORT", os.getenv("GRADIO_SERVER_PORT", "7860"))),
    }
    if "theme" in inspect.signature(gr.Blocks.launch).parameters:
        launch_kwargs["theme"] = app_theme
    demo.launch(**launch_kwargs)

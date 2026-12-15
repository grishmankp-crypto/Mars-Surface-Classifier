"""Gradio web application for the Mars Surface Classifier."""

from __future__ import annotations

import inspect
import os
import warnings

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
    print(
        f"Initialized — classes={CLASS_NAMES}, input_scale={INPUT_SCALE}, gradcam={grad_bundle is not None}"
    )
except Exception as exc:
    init_error = str(exc)
    print(f"Initialization failed: {init_error}")


CUSTOM_CSS = """
.gradio-container {
    max-width: 1120px !important;
    margin: 0 auto !important;
    padding: 28px 20px 44px !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
}
.mars-header {
    border-bottom: 1px solid #cbd5e1;
    padding-bottom: 16px;
    margin-bottom: 20px;
}
.mars-header h1 {
    font-size: 1.85rem !important;
    font-weight: 600 !important;
    letter-spacing: -0.02em;
    margin: 0 0 6px 0 !important;
    color: #0f172a;
}
.mars-header p {
    font-size: 0.96rem !important;
    color: #475569;
    margin: 0 !important;
    line-height: 1.5;
}
.dark .mars-header {
    border-bottom-color: #334155;
}
.dark .mars-header h1 {
    color: #f8fafc;
}
.dark .mars-header p {
    color: #94a3b8;
}
.mars-instructions {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 14px 16px;
    font-size: 0.88rem;
    line-height: 1.55;
    color: #334155;
}
.dark .mars-instructions {
    background: #1e293b;
    border-color: #334155;
    color: #cbd5e1;
}
.mars-result-card {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-left: 4px solid #9a3412;
    border-radius: 8px;
    padding: 14px 18px;
}
.dark .mars-result-card {
    background: #1e293b;
    border-color: #334155;
    border-left-color: #c2410c;
}
button.primary {
    background: #0f172a !important;
    color: #ffffff !important;
    border: 1px solid #0f172a !important;
    font-weight: 500 !important;
    letter-spacing: 0.01em;
}
button.primary:hover {
    background: #1e293b !important;
}
.dark button.primary {
    background: #9a3412 !important;
    border-color: #9a3412 !important;
}
.dark button.primary:hover {
    background: #7c2d12 !important;
}
footer {
    display: none !important;
}
"""


def _empty_plot(message: str):
    fig, ax = plt.subplots(figsize=(5.5, 3.2), facecolor="#ffffff")
    ax.set_facecolor("#ffffff")
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=10.5, color="#64748b")
    ax.axis("off")
    plt.tight_layout()
    return fig


def _error_outputs(message: str):
    dummy = Image.new("RGB", IMAGE_SIZE, (241, 245, 249))
    return message, dummy, _empty_plot("Unable to process image"), "Error", "Error"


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
        return score, score > 0.70, "Prototype Distance"

    score = float(np.clip(1.0 - (confidence / 100.0) + (entropy / max_entropy) * 0.3, 0.0, 1.0))
    return score, score > 0.65, "Entropy + Confidence"


def analyze_mars_image(pil_image: Image.Image | None, mc_passes: int = 25):
    """Run terrain classification, vectorized MC Dropout uncertainty, Grad-CAM, and OOD check."""
    if init_error is not None or model is None:
        return _error_outputs(f"**Initialization error:** {init_error}")

    if pil_image is None:
        dummy = Image.new("RGB", IMAGE_SIZE, (241, 245, 249))
        return (
            "Upload a surface image and click **Run Classification** to view results.",
            dummy,
            _empty_plot("Awaiting input image"),
            "Awaiting input",
            "Awaiting input",
        )

    try:
        img_uint8, img_batch = preprocess_pil_image(
            pil_image, image_size=IMAGE_SIZE, input_scale=INPUT_SCALE
        )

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

        heatmap = compute_gradcam_heatmap(img_batch, grad_bundle, pred_idx)
        overlay_pil = Image.fromarray(overlay_heatmap(img_uint8, heatmap, image_size=IMAGE_SIZE))

        top_n = min(NUM_CLASSES, 6)
        sorted_idx = np.argsort(mean_preds)[::-1][:top_n]
        top_cls = [CLASS_NAMES[i].capitalize() for i in sorted_idx]
        top_conf = [float(mean_preds[i]) * 100.0 for i in sorted_idx]

        fig, ax = plt.subplots(figsize=(5.5, max(3.0, top_n * 0.65)), facecolor="#ffffff")
        ax.set_facecolor("#ffffff")
        bar_cols = ["#9a3412" if c.lower() == pred_class else "#64748b" for c in top_cls]
        bars = ax.barh(top_cls[::-1], top_conf[::-1], color=bar_cols[::-1], height=0.55)
        ax.set_xlim(0, 112)
        ax.set_xlabel("Probability (%)", fontsize=9, color="#475569")
        ax.tick_params(colors="#334155", labelsize=9.5)
        ax.xaxis.grid(True, linestyle="--", alpha=0.35, color="#cbd5e1")
        ax.set_axisbelow(True)
        for bar, val in zip(bars, top_conf[::-1]):
            ax.text(
                val + 1.5,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%",
                va="center",
                fontsize=9,
                color="#0f172a",
            )
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines["left"].set_color("#cbd5e1")
        ax.spines["bottom"].set_color("#cbd5e1")
        plt.tight_layout()

        level = "High" if uncertainty_pct > 50 else "Moderate" if uncertainty_pct > 25 else "Low"
        pred_text = (
            f"### Predicted Class: {pred_class.capitalize()}\n"
            f"- **Confidence:** {confidence:.1f}% (±{epistemic_std:.1f}% across {int(mc_passes)} MC passes)\n"
            f"- **Uncertainty:** {uncertainty_pct:.1f}% ({level})"
        )
        unc_text = (
            f"Shannon Entropy: {entropy:.4f} / {max_entropy:.4f}\n"
            f"Epistemic Std: ±{epistemic_std:.2f}% | Level: {level}"
        )
        anom_text = (
            f"Out-of-Distribution Flagged (Score: {anomaly_score:.3f} via {anomaly_method})"
            if is_anomaly
            else f"Within Known Distribution (Score: {anomaly_score:.3f} via {anomaly_method})"
        )
        return pred_text, overlay_pil, fig, unc_text, anom_text

    except Exception as exc:
        return _error_outputs(f"**Processing error:** {exc}")
    finally:
        plt.close("all")


def build_demo() -> tuple[gr.Blocks, gr.themes.Theme]:
    """Construct the formal Gradio web interface."""
    theme = gr.themes.Default(
        primary_hue="slate",
        secondary_hue="stone",
        neutral_hue="slate",
        font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    ).set(
        body_background_fill="#ffffff",
        body_background_fill_dark="#0f172a",
        block_background_fill="#ffffff",
        block_background_fill_dark="#1e293b",
        block_border_color="#e2e8f0",
        block_border_color_dark="#334155",
        block_label_background_fill="#f1f5f9",
        block_label_background_fill_dark="#334155",
        block_label_text_color="#334155",
        block_label_text_color_dark="#e2e8f0",
        block_title_text_color="#0f172a",
        block_title_text_color_dark="#f8fafc",
    )

    launch_params = inspect.signature(gr.Blocks.launch).parameters
    blocks_kwargs: dict = {"title": "Mars Surface Classifier"}
    if "theme" not in launch_params:
        blocks_kwargs["theme"] = theme
    if "css" not in launch_params:
        blocks_kwargs["css"] = CUSTOM_CSS

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(
            """
            <div class="mars-header">
                <h1>Mars Surface Classifier</h1>
                <p>
                    Terrain classification for planetary surface imagery with Grad-CAM spatial attention,
                    Monte Carlo Dropout uncertainty estimation, and out-of-distribution scoring.
                </p>
            </div>
            """
        )

        with gr.Row(equal_height=False):
            with gr.Column(scale=4):
                input_image = gr.Image(
                    type="pil",
                    label="Surface Image Input",
                    height=280,
                )
                mc_slider = gr.Slider(
                    minimum=5,
                    maximum=50,
                    value=25,
                    step=5,
                    label="Monte Carlo Dropout Passes",
                )
                analyze_btn = gr.Button("Run Classification", variant="primary", size="lg")

                gr.HTML(
                    f"""
                    <div class="mars-instructions">
                        <strong>Instructions</strong>
                        <ol style="margin: 6px 0 8px 18px; padding: 0;">
                            <li>Upload a rover or ground-level surface image (JPG or PNG).</li>
                            <li>Adjust Monte Carlo passes if needed (25 is recommended).</li>
                            <li>Click <strong>Run Classification</strong> to inspect predictions and attention maps.</li>
                        </ol>
                        <strong>Supported classes:</strong> {', '.join(c.capitalize() for c in CLASS_NAMES)}
                    </div>
                    """
                )

            with gr.Column(scale=7):
                prediction_out = gr.Markdown(
                    value="Upload a surface image and click **Run Classification** to view results.",
                    elem_classes=["mars-result-card"],
                )
                with gr.Row():
                    gradcam_out = gr.Image(
                        type="pil",
                        label="Grad-CAM Attention Overlay",
                        height=240,
                    )
                    confidence_plot = gr.Plot(label="Class Probability Distribution")
                with gr.Row():
                    uncertainty_out = gr.Textbox(
                        label="Predictive Uncertainty (Shannon Entropy)",
                        lines=2,
                        interactive=False,
                    )
                    anomaly_out = gr.Textbox(
                        label="Out-of-Distribution Check",
                        lines=2,
                        interactive=False,
                    )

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
**Methodology Overview**

| Module | Implementation |
|---|---|
| **Backbone** | EfficientNetB3 fine-tuned via 3-stage transfer learning |
| **Explainability** | Connected Grad-CAM computed over the final convolutional layer (`top_conv`) |
| **Uncertainty** | Vectorized Monte Carlo Dropout forward passes + Shannon entropy |
| **Out-of-Distribution** | Prototype feature distance (when reference prototypes are loaded) or entropy-confidence score |
"""
        )
    return demo, theme


demo, app_theme = build_demo()

if __name__ == "__main__":
    launch_kwargs: dict = {
        "server_name": os.getenv("GRADIO_SERVER_NAME", "0.0.0.0"),
        "server_port": int(os.getenv("PORT", os.getenv("GRADIO_SERVER_PORT", "7860"))),
    }
    launch_params = inspect.signature(gr.Blocks.launch).parameters
    if "theme" in launch_params:
        launch_kwargs["theme"] = app_theme
    if "css" in launch_params:
        launch_kwargs["css"] = CUSTOM_CSS
    demo.launch(**launch_kwargs)

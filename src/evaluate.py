"""Phase 2: Grad-CAM explainability, embedding projections, and MC Dropout evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE

from src.config import ARTIFACTS_DIR, load_model_metadata
from src.data import load_images_and_labels
from src.model import (
    build_embedding_extractor,
    build_gradcam_bundle,
    compute_gradcam_heatmap,
    load_classifier,
    mc_dropout_predict,
    overlay_heatmap,
)


def evaluate_pipeline(
    test_dir: Path,
    model_path: Path | None = None,
    artifacts_dir: Path = ARTIFACTS_DIR,
    mc_passes: int = 50,
) -> None:
    """Run Grad-CAM, embedding extraction + t-SNE/UMAP, and MC Dropout on a test folder."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    meta = load_model_metadata()
    class_names = meta["class_names"]
    input_scale = meta["input_scale"]

    model = load_classifier(model_path)
    grad_bundle = build_gradcam_bundle(model)
    emb_model = build_embedding_extractor(model)

    test_images, test_labels, _ = load_images_and_labels(test_dir, input_scale=input_scale)
    test_enc = np.array([class_names.index(lbl) for lbl in test_labels])

    # 1. Grad-CAM grid (2 samples per class)
    viz_indices: list[int] = []
    for cls_idx in range(len(class_names)):
        idxs = np.where(test_enc == cls_idx)[0]
        viz_indices.extend(idxs[:2].tolist())

    if viz_indices:
        fig, axes = plt.subplots(len(viz_indices), 3, figsize=(12, 4 * len(viz_indices)))
        if len(viz_indices) == 1:
            axes = [axes]
        for row, idx in enumerate(viz_indices):
            img_arr = test_images[idx]
            img_uint8 = (img_arr * 255.0).clip(0, 255).astype(np.uint8) if input_scale == "0_1" else img_arr.clip(0, 255).astype(np.uint8)
            batch = np.expand_dims(img_arr, axis=0)
            preds = model.predict(batch, verbose=0)[0]
            pred_idx = int(np.argmax(preds))
            heatmap = compute_gradcam_heatmap(batch, grad_bundle, pred_idx)
            overlaid = overlay_heatmap(img_uint8, heatmap)

            axes[row][0].imshow(img_uint8)
            axes[row][0].set_title(f"Original (True: {test_labels[idx]})")
            axes[row][0].axis("off")
            axes[row][1].imshow(heatmap, cmap="jet", vmin=0, vmax=1)
            axes[row][1].set_title("Grad-CAM Heatmap")
            axes[row][1].axis("off")
            axes[row][2].imshow(overlaid)
            axes[row][2].set_title(f"Overlay: {class_names[pred_idx]} ({preds[pred_idx] * 100:.1f}%)")
            axes[row][2].axis("off")
        plt.tight_layout()
        plt.savefig(artifacts_dir / "phase2_gradcam.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # 2. 128-dim embeddings + t-SNE (and UMAP if installed)
    if emb_model is not None:
        embeddings = emb_model.predict(test_images, batch_size=16, verbose=0)
        np.save(artifacts_dir / "embeddings.npy", embeddings)
        perplexity = min(30, max(5, len(test_images) // 4))
        tsne_2d = TSNE(n_components=2, random_state=42, perplexity=perplexity).fit_transform(embeddings)

        fig, ax = plt.subplots(figsize=(8, 6))
        for cls_idx, cls_name in enumerate(class_names):
            mask = test_enc == cls_idx
            ax.scatter(tsne_2d[mask, 0], tsne_2d[mask, 1], label=cls_name, alpha=0.75, s=55)
        ax.set_title("Phase 2 — t-SNE Projection of 128-dim Embeddings")
        ax.legend()
        plt.tight_layout()
        plt.savefig(artifacts_dir / "phase2_embeddings.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # 3. Vectorized MC Dropout
    all_means, all_entropies = [], []
    for img_arr in test_images:
        mean_p, _, entropy = mc_dropout_predict(model, np.expand_dims(img_arr, axis=0), n_passes=mc_passes)
        all_means.append(mean_p)
        all_entropies.append(entropy)

    all_means_np = np.array(all_means)
    all_entropies_np = np.array(all_entropies)
    np.save(artifacts_dir / "entropies.npy", all_entropies_np)

    mc_acc = (np.argmax(all_means_np, axis=1) == test_enc).mean() * 100
    print(f"MC Dropout accuracy ({mc_passes} passes): {mc_acc:.2f}% | Mean entropy: {all_entropies_np.mean():.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2 explainability and MC Dropout evaluation.")
    parser.add_argument("--test-dir", type=Path, required=True, help="Directory with test images.")
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--mc-passes", type=int, default=50)
    args = parser.parse_args()
    evaluate_pipeline(
        test_dir=args.test_dir,
        model_path=args.model_path,
        artifacts_dir=args.artifacts_dir,
        mc_passes=args.mc_passes,
    )


if __name__ == "__main__":
    main()

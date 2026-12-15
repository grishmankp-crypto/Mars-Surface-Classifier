"""Phase 3: Prototypical Networks, few-shot evaluation, and prototype OOD anomaly detection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report

from src.config import ARTIFACTS_DIR, load_model_metadata
from src.data import load_images_and_labels
from src.model import build_embedding_extractor, load_classifier


def compute_prototypes(
    features: np.ndarray,
    labels: np.ndarray,
    class_names: list[str],
) -> dict[str, np.ndarray]:
    """Compute mean embedding prototype for each class."""
    return {
        cls: features[labels == cls].mean(axis=0)
        for cls in class_names
        if np.any(labels == cls)
    }


def prototypical_predict(
    query_features: np.ndarray,
    prototypes: dict[str, np.ndarray],
) -> tuple[list[str], np.ndarray]:
    """Classify query embeddings by nearest Euclidean prototype and return min distances."""
    names = list(prototypes.keys())
    proto_matrix = np.stack([prototypes[c] for c in names])  # (C, D)
    diffs = query_features[:, np.newaxis, :] - proto_matrix[np.newaxis, :, :]
    dists = np.linalg.norm(diffs, axis=2)  # (N, C)
    min_idx = np.argmin(dists, axis=1)
    min_dists = dists[np.arange(len(query_features)), min_idx]
    return [names[i] for i in min_idx], min_dists


def run_few_shot(
    data_dir: Path,
    model_path: Path | None = None,
    artifacts_dir: Path = ARTIFACTS_DIR,
    k_shots: tuple[int, ...] = (1, 3, 5, 10, 20),
    n_trials: int = 10,
) -> None:
    """Evaluate few-shot prototypical classification and export prototypes.npz for inference."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    meta = load_model_metadata()
    class_names = meta["class_names"]
    input_scale = meta["input_scale"]

    backbone = load_classifier(model_path)
    extractor = build_embedding_extractor(backbone)
    if extractor is None:
        raise RuntimeError("Could not locate Dense(128) embedding layer in model.")

    train_imgs, train_lbls, _ = load_images_and_labels(data_dir / "train", input_scale=input_scale)
    test_imgs, test_lbls, _ = load_images_and_labels(data_dir / "test", input_scale=input_scale)

    train_feats = extractor.predict(train_imgs, batch_size=16, verbose=0)
    test_feats = extractor.predict(test_imgs, batch_size=16, verbose=0)

    prototypes = compute_prototypes(train_feats, train_lbls, class_names)
    preds_full, min_dists = prototypical_predict(test_feats, prototypes)
    full_acc = float(np.mean(np.array(preds_full) == test_lbls) * 100.0)
    print(f"Prototypical accuracy (full data): {full_acc:.2f}%")
    print(classification_report(test_lbls, preds_full, target_names=class_names))

    dist_min = float(min_dists.min())
    dist_max = float(min_dists.max())
    anomaly_scores = (min_dists - dist_min) / (dist_max - dist_min + 1e-8)

    proto_names = list(prototypes.keys())
    proto_matrix = np.stack([prototypes[c] for c in proto_names])
    np.savez(
        artifacts_dir / "prototypes.npz",
        class_names=np.array(proto_names),
        proto_matrix=proto_matrix,
        dist_min=np.array([dist_min], dtype=np.float32),
        dist_max=np.array([dist_max], dtype=np.float32),
    )

    rng = np.random.default_rng(42)
    few_shot_results: dict[str, dict[str, float]] = {}
    for k in k_shots:
        accs = []
        for _ in range(n_trials):
            s_feats, s_lbls = [], []
            for cls in class_names:
                cls_idx = np.where(train_lbls == cls)[0]
                chosen = rng.choice(cls_idx, size=min(k, len(cls_idx)), replace=False)
                s_feats.append(train_feats[chosen])
                s_lbls.extend([cls] * len(chosen))
            trial_protos = compute_prototypes(np.vstack(s_feats), np.array(s_lbls), class_names)
            trial_preds, _ = prototypical_predict(test_feats, trial_protos)
            accs.append(float(np.mean(np.array(trial_preds) == test_lbls)))
        few_shot_results[str(k)] = {"mean": float(np.mean(accs)), "std": float(np.std(accs))}
        print(f"  {k:>2d}-shot: {np.mean(accs) * 100:.1f}% +/- {np.std(accs) * 100:.1f}%")

    summary = {
        "class_names": class_names,
        "full_prototypical_acc": full_acc,
        "few_shot_results": few_shot_results,
        "anomaly_threshold": 0.7,
        "flagged_count": int((anomaly_scores > 0.7).sum()),
    }
    with (artifacts_dir / "phase3_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 prototypical few-shot and OOD pipeline.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory with train/ and test/ folders.")
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS_DIR)
    args = parser.parse_args()
    run_few_shot(data_dir=args.data_dir, model_path=args.model_path, artifacts_dir=args.artifacts_dir)


if __name__ == "__main__":
    main()

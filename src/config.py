"""Shared configuration, path resolution, and metadata helpers for MaRS."""

from __future__ import annotations

import json
import os
import pickle
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

DEFAULT_MODEL_FILENAME = "mars_phase1_efficientnet.keras"
HF_SPACE_REPO_ID = "grishmank/Mars-Surface-Classifier"
HF_MODEL_URL = (
    f"https://huggingface.co/spaces/{HF_SPACE_REPO_ID}/resolve/main/{DEFAULT_MODEL_FILENAME}"
)

IMAGE_SIZE = (224, 224)
DEFAULT_CLASS_NAMES = ["cracked", "gravel", "sand", "sedimentary"]


def resolve_existing_path(*candidates: Path) -> Path | None:
    """Return the first candidate path that exists on disk, or None."""
    for path in candidates:
        if path.exists():
            return path
    return None


def get_model_path() -> Path | None:
    """Locate the trained Keras model across standard local and Space paths."""
    return resolve_existing_path(
        MODELS_DIR / DEFAULT_MODEL_FILENAME,
        PROJECT_ROOT / DEFAULT_MODEL_FILENAME,
    )


def load_model_metadata() -> dict[str, Any]:
    """Load class names and input scaling configuration cleanly without fragile pickles."""
    meta_path = resolve_existing_path(
        ARTIFACTS_DIR / "class_names.json",
        PROJECT_ROOT / "class_names.json",
    )
    if meta_path is not None:
        with meta_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("class_names"):
            return {
                "class_names": list(data["class_names"]),
                "input_scale": data.get("input_scale", "0_1"),
                "image_size": tuple(data.get("image_size", IMAGE_SIZE)),
            }

    summary_path = resolve_existing_path(
        ARTIFACTS_DIR / "phase3_summary.json",
        PROJECT_ROOT / "phase3_summary.json",
    )
    if summary_path is not None:
        with summary_path.open("r", encoding="utf-8") as f:
            summary = json.load(f)
        if summary.get("class_names"):
            return {
                "class_names": list(summary["class_names"]),
                "input_scale": "0_1",
                "image_size": IMAGE_SIZE,
            }

    pkl_path = resolve_existing_path(
        ARTIFACTS_DIR / "label_encoder.pkl",
        PROJECT_ROOT / "label_encoder.pkl",
    )
    if pkl_path is not None:
        with pkl_path.open("rb") as f:
            encoder = pickle.load(f)
        return {
            "class_names": [str(c) for c in encoder.classes_],
            "input_scale": "0_1",
            "image_size": IMAGE_SIZE,
        }

    return {
        "class_names": list(DEFAULT_CLASS_NAMES),
        "input_scale": "0_1",
        "image_size": IMAGE_SIZE,
    }


def save_model_metadata(
    class_names: list[str],
    input_scale: str = "0_255",
    image_size: tuple[int, int] = IMAGE_SIZE,
    out_dir: Path | None = None,
) -> Path:
    """Persist version-proof class metadata to artifacts/class_names.json."""
    target_dir = out_dir or ARTIFACTS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / "class_names.json"
    payload = {
        "class_names": list(class_names),
        "input_scale": input_scale,
        "image_size": list(image_size),
    }
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return out_path

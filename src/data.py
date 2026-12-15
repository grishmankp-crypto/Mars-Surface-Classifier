"""Image loading, preprocessing, and augmentation helpers for MaRS."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

from src.config import IMAGE_SIZE

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def preprocess_pil_image(
    pil_image: Image.Image,
    image_size: tuple[int, int] = IMAGE_SIZE,
    input_scale: str = "0_255",
) -> tuple[np.ndarray, np.ndarray]:
    """Convert a PIL image to an RGB uint8 preview array and a batched float32 tensor.

    Args:
        pil_image: Source PIL image.
        image_size: Target (width, height) dimensions.
        input_scale: ``"0_255"`` for EfficientNetB3's built-in rescaling layer,
            or ``"0_1"`` for legacy weights trained on pre-normalized inputs.

    Returns:
        Tuple of ``(img_uint8, img_batch)`` where ``img_uint8`` has shape
        ``(H, W, 3)`` and ``img_batch`` has shape ``(1, H, W, 3)``.
    """
    resized = pil_image.convert("RGB").resize(image_size)
    img_uint8 = np.array(resized, dtype=np.uint8)
    arr = img_uint8.astype(np.float32)
    if input_scale == "0_1":
        arr = arr / 255.0
    return img_uint8, np.expand_dims(arr, axis=0)


def _iter_labeled_files(data_dir: Path) -> Iterable[tuple[Path, str]]:
    """Yield (image_path, class_label) from either flat prefixed files or class subfolders."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    for entry in sorted(data_dir.iterdir()):
        if entry.is_dir():
            label = entry.name
            for sub in sorted(entry.iterdir()):
                if sub.is_file() and sub.suffix.lower() in VALID_EXTENSIONS:
                    yield sub, label
        elif entry.is_file() and entry.suffix.lower() in VALID_EXTENSIONS and "_" in entry.name:
            yield entry, entry.name.split("_", 1)[0]


def load_images_and_labels(
    data_dir: Path | str,
    image_size: tuple[int, int] = IMAGE_SIZE,
    input_scale: str = "0_255",
    augment: bool = False,
    aug_multiplier: int = 3,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load labeled terrain images from ``data_dir``.

    Supports both ``<class>_<id>.jpg`` flat directories and ``<class>/<id>.jpg``
    class subdirectories. EfficientNetB3 includes an internal ``Rescaling(1/255)``
    layer, so ``input_scale="0_255"`` should be used when training from scratch.
    """
    data_path = Path(data_dir)
    aug_pipeline = None
    if augment:
        import albumentations as A

        aug_pipeline = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.4),
        ])

    images: list[np.ndarray] = []
    labels: list[str] = []
    paths: list[str] = []

    for img_path, label in _iter_labeled_files(data_path):
        try:
            with Image.open(img_path) as img:
                img_uint8 = np.array(img.convert("RGB").resize(image_size), dtype=np.uint8)
        except OSError:
            continue

        arr = img_uint8.astype(np.float32)
        if input_scale == "0_1":
            arr = arr / 255.0

        images.append(arr)
        labels.append(label)
        paths.append(str(img_path))

        if aug_pipeline is not None:
            for _ in range(aug_multiplier):
                aug_img = aug_pipeline(image=img_uint8)["image"].astype(np.float32)
                if input_scale == "0_1":
                    aug_img = aug_img / 255.0
                images.append(aug_img)
                labels.append(label)
                paths.append(str(img_path))

    if not images:
        raise ValueError(f"No valid labeled images found in {data_path}")

    return np.array(images, dtype=np.float32), np.array(labels), paths

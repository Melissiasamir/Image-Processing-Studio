"""
Utility helpers for the Image Processing Studio.
"""

import numpy as np
from skimage import io as skio


def load_image(path: str) -> np.ndarray:
    """Load image from disk and normalise to uint8."""
    img = skio.imread(path)
    if img.dtype != np.uint8:
        img = (img * 255).clip(0, 255).astype(np.uint8)
    return img


def save_image(path: str, image: np.ndarray) -> None:
    """Save numpy array to disk."""
    skio.imsave(path, image)


def ensure_rgb(image: np.ndarray) -> np.ndarray:
    """Ensure image is RGB (3-channel uint8)."""
    if len(image.shape) == 2:
        return np.stack([image] * 3, axis=-1)
    if image.shape[2] == 4:          # RGBA → RGB
        return image[:, :, :3]
    return image


def ensure_gray(image: np.ndarray) -> np.ndarray:
    """Ensure image is single-channel grayscale uint8."""
    if len(image.shape) == 3:
        return np.mean(image, axis=2).astype(np.uint8)
    return image

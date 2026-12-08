"""OpenCV post-processing: turn a soft segmentation map into a clean alpha mask and composite it."""
from __future__ import annotations

import cv2
import numpy as np


def refine_mask(
    mask: np.ndarray,
    threshold: float = 0.5,
    kernel_size: int = 5,
    blur_sigma: float = 2.0,
    keep_largest: bool = True,
) -> np.ndarray:
    """Clean a soft (H, W) mask in [0, 1]; return a feathered uint8 mask (0-255)."""
    if mask.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {mask.shape}")

    binary = (np.clip(mask, 0.0, 1.0) >= threshold).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)   # drop speckle
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)  # fill small holes

    if keep_largest:
        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
        if n_labels > 1:
            largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            binary = np.where(labels == largest, 255, 0).astype(np.uint8)

    if blur_sigma > 0:
        binary = cv2.GaussianBlur(binary, (0, 0), blur_sigma)  # feathered edges
    return binary


def to_rgba(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Attach a uint8 alpha mask to an RGB image, giving an RGBA array."""
    if image.shape[:2] != mask.shape:
        raise ValueError("image and mask must share height and width")
    return np.dstack([image, mask]).astype(np.uint8)


def composite(
    image: np.ndarray,
    mask: np.ndarray,
    background: tuple[int, int, int] = (255, 255, 255),
) -> np.ndarray:
    """Alpha-composite the subject over a solid background colour."""
    if image.shape[:2] != mask.shape:
        raise ValueError("image and mask must share height and width")
    alpha = (mask.astype(np.float32) / 255.0)[..., None]
    bg = np.empty_like(image)
    bg[:] = np.asarray(background, dtype=np.uint8)
    out = image.astype(np.float32) * alpha + bg.astype(np.float32) * (1.0 - alpha)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)

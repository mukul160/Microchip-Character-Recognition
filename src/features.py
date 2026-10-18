"""Task 2 style Histogram of Oriented Gradients features (own implementation).

Written from the standard HOG recipe with numpy only.  No scikit-image, no
OpenCV: the feature extractor is explicit project code that can be explained in
the report, which is also why the block/cell/orientation parameters are exposed
instead of fixed.

Pipeline, for an already preprocessed square grayscale image in [0, 1]:
    1. central-difference gradients
    2. unsigned orientation (0..180 degrees) and gradient magnitude
    3. soft binning into ``n_bins`` orientation channels
    4. sum the votes inside each ``cell`` x ``cell`` cell
    5. L2-normalise over each overlapping ``block`` x ``block`` of cells
    6. concatenate

The result is a fixed-length vector determined only by the image size and the
cell/block/bins parameters.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass
class HOGConfig:
    """HOG parameters.

    Defaults are implementation defaults (a common small-image setting), not
    project requirements.
    """

    cell: int = 8
    block: int = 2
    n_bins: int = 9

    def __post_init__(self) -> None:
        if self.cell <= 0:
            raise ValueError("cell size must be positive")
        if self.block <= 0:
            raise ValueError("block size must be positive")
        if self.n_bins <= 0:
            raise ValueError("n_bins must be positive")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HOGConfig":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})


def _gradients(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Central-difference gradients, matching the usual HOG convention."""
    padded = np.pad(image, 1, mode="edge")
    gx = padded[1:-1, 2:] - padded[1:-1, :-2]
    gy = padded[2:, 1:-1] - padded[:-2, 1:-1]
    return gx, gy


def hog_feature_length(image_size: int, config: HOGConfig) -> int:
    """Length of the HOG vector for a given square input size."""
    if image_size % config.cell != 0:
        raise ValueError(
            f"input size {image_size} is not a multiple of the HOG cell size "
            f"{config.cell}; choose an input size that divides evenly "
            "(e.g. 32 with cell 8, or 64 with cell 8)"
        )
    cells = image_size // config.cell
    blocks = cells - config.block + 1
    if blocks <= 0:
        raise ValueError(
            f"a {config.block}x{config.block} block does not fit in a {cells}x{cells} "
            "cell grid; reduce the block size or increase the input size"
        )
    return blocks * blocks * config.block * config.block * config.n_bins


def hog(image: np.ndarray, config: HOGConfig) -> np.ndarray:
    """Extract the HOG descriptor of one 2-D image."""
    image = np.asarray(image, dtype=np.float64)
    if image.ndim != 2 or image.shape[0] != image.shape[1]:
        raise ValueError(f"HOG expects a square 2-D image, got shape {image.shape}")

    gx, gy = _gradients(image)
    magnitude = np.sqrt(gx * gx + gy * gy)
    # Unsigned orientation in [0, pi): a dark-to-light and a light-to-dark edge
    # are the same edge.
    angle = np.arctan2(gy, gx) % np.pi

    n_bins = config.n_bins
    bin_width = np.pi / n_bins
    position = angle / bin_width                 # in [0, n_bins)
    lower = np.floor(position).astype(np.int64)
    weight_upper = position - lower

    cells = image.shape[0] // config.cell
    histograms = np.zeros((cells, cells, n_bins), dtype=np.float64)

    # Pixel -> cell mapping is the same for both soft-binning offsets, so it is
    # computed once.
    cell_y = np.minimum(np.arange(image.shape[0]) // config.cell, cells - 1)
    cell_x = np.minimum(np.arange(image.shape[1]) // config.cell, cells - 1)
    cell_base = cell_y[:, None] * cells * n_bins + cell_x[None, :] * n_bins

    for offset, weight in ((0, 1.0 - weight_upper), (1, weight_upper)):
        index = (lower + offset) % n_bins
        # Scatter-add the weighted magnitudes into the right orientation channel
        # and cell.  np.add.at handles the repeated (cell, bin) pairs correctly.
        weighted = magnitude * weight
        flat_index = cell_base + index
        np.add.at(histograms.reshape(-1), flat_index.ravel(), weighted.ravel())

    # Block normalisation with a small epsilon so a flat block cannot divide by 0.
    block = config.block
    blocks = cells - block + 1
    descriptor = np.empty(blocks * blocks * block * block * n_bins, dtype=np.float64)
    cursor = 0
    for by in range(blocks):
        for bx in range(blocks):
            patch = histograms[by:by + block, bx:bx + block, :].ravel()
            norm = np.sqrt(np.sum(patch * patch) + 1e-6)
            descriptor[cursor:cursor + patch.size] = patch / norm
            cursor += patch.size
    return descriptor


def build_features(
    images: np.ndarray,
    image_size: int,
    feature_source: str,
    hog_config: HOGConfig,
) -> np.ndarray:
    """Turn a ``(n, image_size*image_size)`` matrix into the chosen feature set.

    ``feature_source`` is ``pixels``, ``hog`` or ``both``.  ``both`` is a
    deliberate concatenation so the experiment can show whether hand-crafted
    gradient-orientation features add anything on top of raw pixels.
    """
    images = np.asarray(images)
    if feature_source not in ("pixels", "hog", "both"):
        raise ValueError(f"unknown feature_source {feature_source!r}")

    parts: list[np.ndarray] = []
    if feature_source in ("pixels", "both"):
        parts.append(images.reshape(images.shape[0], -1).astype(np.float64))
    if feature_source in ("hog", "both"):
        hog_matrix = np.empty(
            (images.shape[0], hog_feature_length(image_size, hog_config)),
            dtype=np.float64,
        )
        for i in range(images.shape[0]):
            hog_matrix[i] = hog(
                images[i].reshape(image_size, image_size), hog_config
            )
        parts.append(hog_matrix)
    return np.concatenate(parts, axis=1)

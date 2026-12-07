"""Spectral indices used to separate vegetation, water and bare or built land."""

from __future__ import annotations

import numpy as np

from .config import BANDS

_I = {name: i for i, name in enumerate(BANDS)}


def _normalised_difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    denom = a + b
    out = np.zeros_like(a)
    np.divide(a - b, denom, out=out, where=denom != 0)
    return out


def ndvi(cube: np.ndarray) -> np.ndarray:
    """Normalised Difference Vegetation Index: (NIR - Red) / (NIR + Red)."""
    return _normalised_difference(cube[_I["nir"]], cube[_I["red"]])


def ndwi(cube: np.ndarray) -> np.ndarray:
    """McFeeters NDWI for open water: (Green - NIR) / (Green + NIR)."""
    return _normalised_difference(cube[_I["green"]], cube[_I["nir"]])


def mndwi(cube: np.ndarray) -> np.ndarray:
    """Modified NDWI (Xu 2006): (Green - SWIR1) / (Green + SWIR1).

    Separates water from built-up land better than NDWI.
    """
    return _normalised_difference(cube[_I["green"]], cube[_I["swir1"]])


def feature_stack(cube: np.ndarray) -> np.ndarray:
    """Bands plus indices as a (features, rows, cols) array."""
    return np.concatenate(
        [cube, ndvi(cube)[None], ndwi(cube)[None], mndwi(cube)[None]], axis=0
    )

"""From-to change matrix and per-class area summaries."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def class_areas(classified: np.ndarray) -> pd.Series:
    """Mapped area of each class in hectares."""
    counts = np.bincount(classified.ravel(), minlength=len(config.CLASSES))
    names = [config.CLASSES[k] for k in sorted(config.CLASSES)]
    return pd.Series(counts * config.PIXEL_AREA_HA, index=names, name="area_ha")


def change_matrix(before: np.ndarray, after: np.ndarray) -> pd.DataFrame:
    """Hectares moving from each class (rows) to each class (columns)."""
    k = len(config.CLASSES)
    idx = before.astype(np.int64).ravel() * k + after.astype(np.int64).ravel()
    counts = np.bincount(idx, minlength=k * k).reshape(k, k)
    names = [config.CLASSES[c] for c in sorted(config.CLASSES)]
    return pd.DataFrame(
        counts * config.PIXEL_AREA_HA,
        index=pd.Index(names, name="from"),
        columns=pd.Index(names, name="to"),
    )


def change_codes(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """Summary change map used for the figures and the web map.

    0 no change, 1 water loss, 2 forest loss, 3 new built-up, 4 other change.
    """
    out = np.zeros(before.shape, dtype=np.int8)
    changed = before != after
    out[changed] = 4
    out[changed & (after == 4)] = 3
    out[changed & (before == 1)] = 2
    out[changed & (before == 0)] = 1
    return out


CHANGE_LABELS = {
    0: "No change",
    1: "Water loss",
    2: "Forest loss",
    3: "New built-up",
    4: "Other change",
}

CHANGE_COLOURS = {
    0: "#edf2f7",
    1: "#3182ce",
    2: "#2f855a",
    3: "#c53030",
    4: "#a0aec0",
}

"""Build a reproducible two-date landscape and the imagery a sensor would record.

The reference maps are the "truth" against which the classification is checked.
Nothing here comes from a real place: the landscape is generated from smooth
random fields, a lake, a town and a forest block, then changed between dates.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from . import config


def _smooth_field(rng: np.random.Generator, sigma: float) -> np.ndarray:
    field = rng.normal(size=(config.ROWS, config.COLS))
    field = ndimage.gaussian_filter(field, sigma=sigma)
    return (field - field.mean()) / field.std()


def _ellipse(cy: float, cx: float, ry: float, rx: float) -> np.ndarray:
    yy, xx = np.mgrid[0 : config.ROWS, 0 : config.COLS]
    return ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1.0


def reference_maps(seed: int = config.SEED) -> dict[int, np.ndarray]:
    """Return the true land cover map for each year as integer class codes."""
    rng = np.random.default_rng(seed)
    terrain = _smooth_field(rng, sigma=18)
    texture = _smooth_field(rng, sigma=6)

    base = np.full((config.ROWS, config.COLS), 3, dtype=np.int8)  # grassland
    base[(terrain + 0.4 * texture) > 0.15] = 2  # cropland on gentler ground
    base[(terrain + 0.3 * texture) > 1.0] = 1  # forest on the higher ground

    lake = _ellipse(70, 220, 38, 55) & (texture < 1.2)
    town_2018 = _ellipse(215, 85, 28, 34)
    base[town_2018] = 4
    base[lake] = 0

    y2018 = base.copy()

    # 2024 changes: the lake shrinks, the town spreads east, part of the forest
    # is cleared for cropland.
    y2024 = base.copy()
    lake_2024 = _ellipse(72, 222, 30, 46) & (texture < 1.2)
    shore = lake & ~lake_2024
    y2024[shore] = 3

    town_2024 = _ellipse(215, 100, 36, 52)
    y2024[town_2024 & (y2024 != 0)] = 4

    clearing = (base == 1) & (_ellipse(245, 262, 42, 48))
    y2024[clearing] = 2

    return {config.YEARS[0]: y2018, config.YEARS[1]: y2024}


def simulate_scene(
    land_cover: np.ndarray, seed: int, illumination: float = 1.0
) -> np.ndarray:
    """Return a (bands, rows, cols) reflectance cube for a land cover map.

    Each pixel takes its class spectrum, scaled by a small per-scene
    illumination factor, plus sensor noise. A light blur mixes boundary pixels
    the way a real sensor's point spread does.
    """
    rng = np.random.default_rng(seed)
    n_bands = len(config.BANDS)
    cube = np.zeros((n_bands, *land_cover.shape), dtype=np.float32)
    for code, spectrum in config.SPECTRA.items():
        mask = land_cover == code
        for b in range(n_bands):
            cube[b][mask] = spectrum[b]
    within_class = 1.0 + 0.18 * rng.normal(size=land_cover.shape)
    for b in range(n_bands):
        cube[b] = ndimage.gaussian_filter(cube[b] * within_class, sigma=0.7)
        cube[b] = cube[b] * illumination + rng.normal(
            0, config.NOISE_SD[b], size=land_cover.shape
        )
    return np.clip(cube, 0.001, 1.0)


def build_dataset(seed: int = config.SEED):
    """Return reference maps and simulated scenes for both years."""
    refs = reference_maps(seed)
    scenes = {
        year: simulate_scene(refs[year], seed=seed + i + 1, illumination=1.0 + 0.04 * i)
        for i, year in enumerate(config.YEARS)
    }
    return refs, scenes

"""Accuracy assessment of a classified map against reference labels.

Follows the good-practice approach of Olofsson et al. (2014): a stratified
random sample by mapped class, an error matrix, user's and producer's
accuracy, and area estimates adjusted for the map's errors with 95%
confidence intervals.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def error_matrix(mapped: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Sample counts with mapped classes as rows and reference classes as columns."""
    k = len(config.CLASSES)
    idx = mapped.astype(np.int64) * k + reference.astype(np.int64)
    return np.bincount(idx, minlength=k * k).reshape(k, k)


def overall_accuracy(matrix: np.ndarray) -> float:
    return float(np.trace(matrix) / matrix.sum())


def cohens_kappa(matrix: np.ndarray) -> float:
    n = matrix.sum()
    observed = np.trace(matrix) / n
    expected = float((matrix.sum(axis=1) * matrix.sum(axis=0)).sum()) / n**2
    return float((observed - expected) / (1 - expected))


def users_producers(matrix: np.ndarray) -> pd.DataFrame:
    names = [config.CLASSES[k] for k in sorted(config.CLASSES)]
    diag = np.diag(matrix).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        users = diag / matrix.sum(axis=1)
        producers = diag / matrix.sum(axis=0)
    return pd.DataFrame(
        {"users_accuracy": users, "producers_accuracy": producers}, index=names
    )


def area_adjusted_estimates(
    matrix: np.ndarray, mapped_area_ha: np.ndarray
) -> pd.DataFrame:
    """Error-adjusted area per class with a 95% confidence interval.

    `matrix` holds sample counts (map rows, reference columns) from a sample
    stratified by mapped class; `mapped_area_ha` is the mapped area of each class.
    """
    total = mapped_area_ha.sum()
    weights = mapped_area_ha / total
    n_i = matrix.sum(axis=1, keepdims=True).astype(float)
    p = weights[:, None] * matrix / n_i  # estimated area proportions
    area = p.sum(axis=0) * total

    frac = matrix / n_i
    var = (weights[:, None] ** 2 * frac * (1 - frac) / (n_i - 1)).sum(axis=0)
    ci95 = 1.96 * np.sqrt(var) * total

    names = [config.CLASSES[k] for k in sorted(config.CLASSES)]
    return pd.DataFrame(
        {
            "mapped_area_ha": mapped_area_ha,
            "adjusted_area_ha": area,
            "ci95_ha": ci95,
        },
        index=names,
    )


def assess(
    classified: np.ndarray,
    reference: np.ndarray,
    exclude: np.ndarray,
    seed: int,
):
    """Draw the validation sample, then return the error matrix and sample positions."""
    from .classify import stratified_sample

    rng = np.random.default_rng(seed)
    r, c = stratified_sample(classified, config.VALIDATION_PER_CLASS, rng, exclude)
    matrix = error_matrix(classified[r, c], reference[r, c])
    return matrix, r, c

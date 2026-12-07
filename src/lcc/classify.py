"""Supervised pixel classification with a random forest."""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from sklearn.ensemble import RandomForestClassifier

from . import config
from .indices import feature_stack


def stratified_sample(
    labels: np.ndarray,
    per_class: int,
    rng: np.random.Generator,
    exclude: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Pick up to `per_class` random pixel positions from each class.

    Returns row and column index arrays. Pixels flagged in `exclude` are never
    chosen, which keeps training and validation samples apart.
    """
    rows, cols = [], []
    allowed = np.ones(labels.shape, bool) if exclude is None else ~exclude
    for code in sorted(config.CLASSES):
        r, c = np.nonzero((labels == code) & allowed)
        if r.size == 0:
            continue
        pick = rng.choice(r.size, size=min(per_class, r.size), replace=False)
        rows.append(r[pick])
        cols.append(c[pick])
    return np.concatenate(rows), np.concatenate(cols)


def train_and_classify(
    cube: np.ndarray, reference: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Train on a stratified sample of the reference map and classify the scene.

    Returns the classified map and a boolean mask of the training pixels.
    """
    rng = np.random.default_rng(seed)
    features = feature_stack(cube)
    n_features = features.shape[0]
    r, c = stratified_sample(reference, config.TRAINING_PER_CLASS, rng)
    X_train = features[:, r, c].T
    y_train = reference[r, c]

    model = RandomForestClassifier(
        n_estimators=150, max_depth=12, random_state=seed, n_jobs=-1
    )
    model.fit(X_train, y_train)

    X_all = features.reshape(n_features, -1).T
    classified = model.predict(X_all).reshape(reference.shape).astype(np.int8)
    classified = majority_filter(classified, size=5)

    training_mask = np.zeros(reference.shape, bool)
    training_mask[r, c] = True
    return classified, training_mask


def majority_filter(classified: np.ndarray, size: int = 3) -> np.ndarray:
    """Replace each pixel with the most common class in its neighbourhood.

    A standard post-classification step that removes isolated misclassified
    pixels ("salt and pepper" noise) without moving real boundaries much.
    """
    k = len(config.CLASSES)
    counts = np.stack(
        [ndimage.uniform_filter((classified == c).astype(np.float32), size=size, mode="nearest")
         for c in range(k)]
    )
    return counts.argmax(axis=0).astype(np.int8)

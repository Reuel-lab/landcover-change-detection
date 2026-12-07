import numpy as np
import pytest

from lcc import accuracy


def test_perfect_map_scores_one():
    m = np.diag([10, 20, 30, 40, 50])
    assert accuracy.overall_accuracy(m) == 1.0
    assert accuracy.cohens_kappa(m) == pytest.approx(1.0)


def test_kappa_textbook_example():
    # Two-class example: po = 0.7, pe = 0.5, kappa = 0.4
    m = np.zeros((5, 5), int)
    m[0, 0], m[0, 1], m[1, 0], m[1, 1] = 35, 15, 15, 35
    assert accuracy.cohens_kappa(m) == pytest.approx(0.4)


def test_area_adjustment_keeps_total_area():
    rng = np.random.default_rng(1)
    m = rng.integers(1, 40, size=(5, 5)) + np.diag([80] * 5)
    mapped = np.array([100.0, 200.0, 300.0, 250.0, 50.0])
    table = accuracy.area_adjusted_estimates(m, mapped)
    assert table["adjusted_area_ha"].sum() == pytest.approx(mapped.sum())
    assert (table["ci95_ha"] >= 0).all()


def test_error_matrix_counts():
    mapped = np.array([0, 0, 1, 2, 2])
    ref = np.array([0, 1, 1, 2, 3])
    m = accuracy.error_matrix(mapped, ref)
    assert m.sum() == 5
    assert m[0, 1] == 1 and m[2, 3] == 1

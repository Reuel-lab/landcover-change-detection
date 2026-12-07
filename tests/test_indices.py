import numpy as np

from lcc.indices import feature_stack, mndwi, ndvi, ndwi


def _cube(blue, green, red, nir, swir):
    return np.array([[[blue]], [[green]], [[red]], [[nir]], [[swir]]], dtype=float)


def test_ndvi_known_value():
    cube = _cube(0.03, 0.06, 0.05, 0.45, 0.2)
    assert np.isclose(ndvi(cube)[0, 0], (0.45 - 0.05) / (0.45 + 0.05))


def test_water_has_positive_ndwi_and_vegetation_negative():
    water = _cube(0.06, 0.07, 0.05, 0.03, 0.02)
    forest = _cube(0.03, 0.06, 0.03, 0.35, 0.15)
    assert ndwi(water)[0, 0] > 0
    assert ndwi(forest)[0, 0] < 0
    assert mndwi(water)[0, 0] > 0


def test_zero_denominator_returns_zero():
    cube = np.zeros((5, 2, 2))
    assert np.all(ndvi(cube) == 0)


def test_feature_stack_shape():
    cube = np.random.default_rng(0).random((5, 4, 6))
    assert feature_stack(cube).shape == (8, 4, 6)

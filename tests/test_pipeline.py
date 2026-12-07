import numpy as np

from lcc import accuracy, config
from lcc.change import change_matrix
from lcc.classify import train_and_classify
from lcc.simulate import build_dataset, reference_maps


def test_simulation_is_reproducible():
    a = reference_maps(7)
    b = reference_maps(7)
    for year in config.YEARS:
        assert np.array_equal(a[year], b[year])


def test_landscape_changes_as_designed():
    refs = reference_maps()
    y0, y1 = config.YEARS
    assert (refs[y1] == 0).sum() < (refs[y0] == 0).sum()  # lake shrinks
    assert (refs[y1] == 4).sum() > (refs[y0] == 4).sum()  # town grows
    assert (refs[y1] == 1).sum() < (refs[y0] == 1).sum()  # forest cleared


def test_classification_is_accurate_on_held_out_sample():
    refs, scenes = build_dataset()
    year = config.YEARS[1]
    classified, training = train_and_classify(scenes[year], refs[year], seed=1)
    matrix, _, _ = accuracy.assess(classified, refs[year], training, seed=2)
    assert accuracy.overall_accuracy(matrix) > 0.85


def test_change_matrix_conserves_area():
    refs = reference_maps()
    y0, y1 = config.YEARS
    total = config.ROWS * config.COLS * config.PIXEL_AREA_HA
    assert np.isclose(change_matrix(refs[y0], refs[y1]).to_numpy().sum(), total)

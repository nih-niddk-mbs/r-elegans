import numpy as np
import pytest

from scripts import isolated_cells as ic


def test_staircase_has_one_step_per_level_and_the_drive_follows_it():
    from scripts import jazz_map as jm
    rows = ic.staircase((0., .01, .5), 10.)
    assert [r[2] for r in rows] == [0., .01, .5] and rows[-1][4] == 30.
    assert float(jm.drive_at(5., rows)) == 0. and float(jm.drive_at(15., rows)) == pytest.approx(.01) and float(jm.drive_at(29., rows)) == pytest.approx(.5)


def test_isolation_vector_switches_off_all_synapses_and_scales_only_the_chosen_channel():
    channels = np.zeros((3, 17), bool)
    channels[:, [8, 13]] = True
    chem = np.zeros((3, 3), bool)
    chem[1, 0] = chem[2, 1] = True
    gap = np.zeros((3, 3), bool)
    gap[0, 2] = gap[2, 0] = True
    masks = dict(channels=channels, chemical=chem, gap=gap)
    v = ic.isolation_vector(masks, {13: 4.})
    assert v.shape == (6 + 2 + 1,) and np.allclose(v[6:], ic.OFF)
    cols = np.nonzero(channels)[1]
    assert np.allclose(v[:6][cols == 13], np.log(4.)) and np.allclose(v[:6][cols == 8], 0.)
    assert np.allclose(ic.isolation_vector(masks)[:6], 0.)


def test_oscillating_uses_the_voltage_range_and_windows_are_the_last_seconds_of_each_step():
    assert ic.oscillating(np.array([-60., -60.]), np.array([-58.5, -59.5])).tolist() == [True, False]
    rows = ic.staircase((0., .01), 10.)
    assert ic.step_windows(rows, 5.) == [(25, 50), (75, 100)]


def test_class_scale_vector_scales_every_free_channel_of_the_listed_cells_only():
    channels = np.zeros((3, 17), bool)
    channels[:, [8, 13]] = True
    chem = np.zeros((3, 3), bool)
    chem[1, 0] = True
    gap = np.zeros((3, 3), bool)
    masks = dict(channels=channels, chemical=chem, gap=gap)
    v = ic.class_scale_vector(masks, [1, 2], 10.)
    rows = np.nonzero(channels)[0]
    assert np.allclose(v[:6][np.isin(rows, [1, 2])], np.log(10.)) and np.allclose(v[:6][rows == 0], 0.) and np.allclose(v[6:], ic.OFF)

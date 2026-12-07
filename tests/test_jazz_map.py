import numpy as np
import pytest

from scripts import jazz_map as jm


def test_schedule_is_a_baseline_a_six_step_ramp_up_and_a_six_step_taper_ending_at_zero_drive():
    rows = jm.schedule()
    assert len(rows) == 13 and rows[0][1] == 'base' and rows[-1][2] == 0. and rows[-1][4] == pytest.approx(200.)
    assert [r[2] for r in rows if r[1] == 'up'] == [.003, .01, .03, .1, .3, 1.]
    assert [r[2] for r in rows if r[1] == 'down'] == [.3, .1, .03, .01, .003, 0.]
    assert all(a[4] == b[3] for a, b in zip(rows[:-1], rows[1:]))


def test_drive_follows_the_step_containing_the_time():
    rows = jm.schedule()
    assert float(jm.drive_at(5., rows)) == 0. and float(jm.drive_at(20., rows)) == pytest.approx(.003)
    assert float(jm.drive_at(100., rows)) == pytest.approx(1.) and float(jm.drive_at(110.5, rows)) == pytest.approx(.3)
    assert float(jm.drive_at(199.9, rows)) == 0.


def test_probe_drives_only_the_masked_neurons_with_conductance_and_weighted_reversal():
    rows = jm.schedule()
    out = jm.make_probe(rows, np.array([1., 0., 1.]), -10.)(55.)
    assert np.allclose(out.conductance_nS, [.03, 0., .03]) and np.allclose(out.weighted_reversal_pA, [-.3, 0., -.3])


def test_measure_window_is_the_last_ten_seconds_of_a_step_in_chunks_and_activity_counts_cells():
    assert jm.chunk_window(20., 35.) == (125, 175)
    vmin, vmax = np.array([-70., -70., -70.]), np.array([-60., -69., -25.])
    out = jm.activity(vmin, vmax, np.array([-40., -40., -40.]), np.array([5., 5., 5.]))
    assert out['n_v5'] == 2 and out['n_rel'] >= 1 and out['n_cross'] == 1

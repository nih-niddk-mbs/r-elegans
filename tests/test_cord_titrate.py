import numpy as np
import pytest

from scripts import cord_titrate as ct


def test_encode_decode_roundtrip_and_start_is_x30():
    z = np.array([-2., 0., np.log(30.), 6.])
    assert np.allclose(ct.decode(ct.encode(z)), z)
    assert ct.decode(ct.encode(np.full(3, ct.Z_START)))[0] == pytest.approx(np.log(30.))


def test_step_metrics_find_swing_period_and_regularity_of_a_sine_and_reject_noise():
    t = np.arange(500)/ct.SAMPLE_HZ
    swing, r, hz = ct.step_metrics(-50. + 12.*np.sin(2*np.pi*1.5*t))
    assert swing == pytest.approx(24., abs=.2) and r > .8 and hz == pytest.approx(1.5, abs=.15) and ct.oscillates(swing, r)
    noise = np.random.default_rng(0).normal(0., 5., 500)
    s2, r2, _ = ct.step_metrics(noise)
    assert r2 < .5 and not ct.oscillates(s2, r2)
    assert ct.step_metrics(np.full(500, -60.))[1] == 0. and not ct.oscillates(0., 1.)
    assert not ct.oscillates(5., .9)


def test_fitness_prefers_longer_runs_then_more_steps_then_larger_swings_and_small_changes():
    z = np.zeros(16)
    run3 = ct.cell_fitness([20.]*3 + [0.]*5, [True]*3 + [False]*5, z)
    split3 = ct.cell_fitness([20., 0., 20., 0., 20., 0., 0., 0.], [True, False, True, False, True, False, False, False], z)
    none_small, none_big = ct.cell_fitness([.01]*8, [False]*8, z), ct.cell_fitness([5.]*8, [False]*8, z)
    assert run3 < split3 < none_big < none_small
    assert ct.cell_fitness([20.]*3 + [0.]*5, [True]*3 + [False]*5, np.full(16, 3.)) > run3
    assert ct.longest_run([True, True, False, True]) == 2


def test_entry_index_and_build_vector_put_the_log_scales_on_the_chosen_cells_only():
    channels = np.zeros((3, 17), bool)
    channels[:, :16] = True
    masks = dict(channels=channels, chemical=np.zeros((3, 3), bool), gap=np.zeros((3, 3), bool))
    index = ct.entry_index(masks, [2, 0])
    assert index.shape == (2, 16) and index[0, 0] == 32 and index[1, 15] == 15
    v = ct.build_vector(masks, index, np.stack([np.full(16, 1.), np.full(16, 2.)]))
    rows = np.nonzero(channels)[0]
    assert np.allclose(v[:48][rows == 2], 1.) and np.allclose(v[:48][rows == 0], 2.) and np.allclose(v[:48][rows == 1], 0.)


def test_measure_returns_swing_r_and_frequency_per_candidate_cell_and_step():
    from scripts import isolated_cells as ic
    rows = ic.staircase((.01, .02), 8.)
    t = np.arange(1600)/ct.SAMPLE_HZ
    series = np.zeros((2, 1600, 3))
    series[1, :, 2] = 10.*np.sin(2*np.pi*2.*t)
    out = ct.measure(series, rows)
    assert out.shape == (2, 3, 2, 3) and out[0].max() == 0. and out[1, 2, 0, 0] == pytest.approx(20., abs=.3) and out[1, 2, 1, 2] == pytest.approx(2., abs=.2)

import numpy as np
import pytest

from scripts import peptide_proxy as pp


def test_sender_series_low_passes_the_summed_release_with_the_given_time_constant():
    steps = 300
    volt = np.full((steps, 3), -100.)           # release ~0 for all cells
    volt[100:, 0] = 100.                        # cell 0 steps to full release at step 100
    thr, slope = np.zeros(3), np.ones(3)
    t, level = pp.sender_series(volt, thr, slope, [0, 1], tau_s=5., dt=.2)
    assert t[0] == pytest.approx(.2) and level[99] < 1e-6
    k = 150                                     # 50 steps = 10 s after the step
    assert level[k] == pytest.approx(1. - np.exp(-(k - 100 + 1)*.2/5.), rel=1e-3)
    assert level[-1] == pytest.approx(1., abs=1e-3)


def test_make_membrane_sets_conductance_and_reversal_on_receivers_only():
    pytest.importorskip('jax')
    t = np.array([1., 2., 3.]); level = np.array([0., 1., 1.])
    fn = pp.make_membrane(t, level, [2], .5, 'inh', n_cells=4)
    m = fn(2.5)
    assert np.allclose(np.asarray(m.conductance_nS), [0, 0, .5, 0])
    assert np.allclose(np.asarray(m.weighted_reversal_pA), [0, 0, -42.5, 0])

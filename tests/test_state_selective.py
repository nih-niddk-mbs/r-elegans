import numpy as np
import pytest

from scripts import state_selective as ss


def test_window_release_uses_the_time_window_and_the_release_curve():
    v = np.zeros((100, 2))
    v[50:, 0] = 100.                                     # cell 0 at full release from step 50 (10.2 s on)
    r = ss.window_release(v, (10.2, 20.), np.zeros(2), np.ones(2))
    assert r.shape[0] == 49 and np.allclose(r[:, 0], 1.) and np.allclose(r[:, 1], .5)


def test_state_table_and_selective_cells_split_rest_and_run_signals():
    rng = np.random.default_rng(0)
    run = np.column_stack([np.clip(.1 + .05*rng.standard_normal(200), 0, 1), np.clip(.8 + .05*rng.standard_normal(200), 0, 1),
                           .5 + .3*np.sin(np.linspace(0, 20, 200)), np.full(200, .4)])
    rest = np.column_stack([np.full(50, .9), np.full(50, .05), np.full(50, .5), np.full(50, .45)])
    t = ss.state_table(run, rest)
    names = ['rest_cell', 'run_cell', 'oscillating', 'flat']
    rest_cells, run_cells = ss.selective(t, names, top=5, margin=.3)
    assert rest_cells == ['rest_cell'] and run_cells == ['run_cell']        # the oscillating cell overlaps the rest value, the flat one differs too little
    assert t['rest_minus_run'][0] == pytest.approx(.8, abs=.05) and t['run_max'][2] > .7 > t['run_min'][2] + .3

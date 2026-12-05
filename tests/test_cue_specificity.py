import numpy as np
import pytest

from scripts import cue_specificity as cs


def test_window_mean_max_uses_the_release_curve_and_the_window():
    T = 100
    v = np.full((T, 2), -60.)
    v[50:70, 0] = 0.                    # t = 10.2 .. 14.0 s
    thr, slope = np.full(2, -30.), np.full(2, 5.)
    mean, mx = cs.window_mean_max(v, (10., 14.), thr, slope)
    assert mx[0] > .99 and mx[1] < .01 and mean[0] > .9


def test_edge_table_ranks_excitatory_partners_by_cue_drive_and_reports_specificity():
    w = np.array([0., .01, .02, .5])
    rev = np.array([0., 0., 0., -80.])            # cell 3 is inhibitory and excluded
    r_rest = np.array([0., 0., .5, 0.])
    d_rel = np.array([0., .8, .8, 1.])
    rows = cs.edge_table(w, rev, r_rest, d_rel, list('ABCD'))
    assert [r['pre'] for r in rows] == ['C', 'B']
    assert rows[0]['cue_drive_nS'] == pytest.approx(.016) and rows[0]['tonic_drive_nS'] == pytest.approx(.01)
    assert rows[1]['specificity'] > 1000 and rows[0]['specificity'] < 2


def test_signed_edge_table_keeps_decreases_and_inhibitory_partners_ranked_by_size():
    w = np.array([.01, .02, .5, .3])
    rev = np.array([0., 0., -80., -80.])
    r_rest = np.array([.5, .5, .2, 0.])
    d_rel = np.array([-.4, .1, .1, 0.])
    rows = cs.edge_table(w, rev, r_rest, d_rel, list('ABCD'), signed=True, min_cue=1e-6)
    assert [(r['pre'], r['kind']) for r in rows] == [('C', 'I'), ('A', 'E'), ('B', 'E')]
    assert rows[1]['cue_drive_nS'] == pytest.approx(-.004)

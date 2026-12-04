import numpy as np
import pytest

from scripts import state_difference as sd


def test_leaf_table_ranks_leaves_by_their_share_of_the_rest_to_cycle_distance():
    segments = [('.slow', 0, 2), ('.fast', 2, 4), ('.same', 4, 5)]
    R = np.zeros(5)
    th = np.linspace(0., 2*np.pi, 8, endpoint=False)
    Cs = [np.array([3., 4., np.cos(t), np.sin(t), 0.]) for t in th]
    rows = sd.leaf_table(segments, R, Cs)
    assert [r['leaf'] for r in rows] == ['.slow', '.fast', '.same'] or rows[0]['leaf'] == '.slow'
    slow = rows[0]
    assert slow['leaf'] == '.slow' and slow['distance'] == pytest.approx(5.) and slow['share'] == pytest.approx(1.) and slow['spread_over_distance'] == pytest.approx(0.)
    fast = [r for r in rows if r['leaf'] == '.fast'][0]
    assert fast['distance'] == pytest.approx(0., abs=1e-12) and fast['phase_spread'] == pytest.approx(1.)
    assert sum(r['share'] for r in rows) == pytest.approx(1.)

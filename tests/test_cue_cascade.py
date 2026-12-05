import numpy as np
import pytest

from scripts import cue_cascade as cc


def test_cascade_reports_largest_change_sign_and_onset_relative_to_the_baseline():
    t = (np.arange(400) + 1)*.05                      # 20 s
    volt = np.full((400, 3), -40.)
    volt[:, 1] += np.where(t >= 10.5, np.minimum((t - 10.5)*20., 5.), 0.)   # cell 1 rises by up to 5 mV from 10.5 s
    volt[:, 2] -= np.where(t >= 11.5, 2., 0.)                              # cell 2 falls by 2 mV from 11.5 s
    rows = {r[0]: r for r in cc.cascade(t, volt, ['a', 'b', 'c'], t_cue=10.)}
    assert rows['a'][1] == 0. and rows['a'][3] is None
    assert rows['b'][1] == pytest.approx(5.) and rows['b'][2] == pytest.approx(5.) and rows['b'][3] == pytest.approx(.55, abs=.06)
    assert rows['c'][2] == pytest.approx(-2.) and rows['c'][3] == pytest.approx(1.5, abs=.06)


def test_cascade_ignores_changes_before_the_cue_and_after_the_response_window():
    t = (np.arange(400) + 1)*.05
    volt = np.full((400, 1), -40.)
    volt[(t > 5.) & (t < 6.)] += 10.                   # before the baseline window of a cue at 10 s
    volt[t >= 14.] += 10.                              # after the 3.5 s response window
    rows = cc.cascade(t, volt, ['a'], t_cue=10.)
    assert rows[0][1] == 0. and rows[0][3] is None

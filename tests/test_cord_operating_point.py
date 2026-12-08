import numpy as np
import pytest

from scripts import cord_operating_point as op


def test_class_members_match_the_cell_names_of_each_class():
    ids = ['AVBL', 'AVBR', 'AVAL', 'DB01', 'DB02', 'VB01', 'DA01', 'RMDR', 'SMDDL', 'AWAL', 'VD02', 'RIML']
    m = op.class_members(ids)
    assert m['AVB'].tolist() == [0, 1] and m['AVA/AVD/AVE'].tolist() == [2] and m['DB'].tolist() == [3, 4] and m['VB'].tolist() == [5]
    assert m['RMD'].tolist() == [7] and m['SMD'].tolist() == [8] and m['VD'].tolist() == [10] and m['RIM/RIB'].tolist() == [11] and m['DD'].tolist() == []


def test_class_row_reports_voltage_release_and_swing_of_the_members():
    vmean = np.array([-70., -30., -20., 0.])
    vmin, vmax = vmean - 1., vmean + np.array([1., 1., 10., 1.])
    thr, slope = np.full(4, -30.), np.full(4, 5.)
    r = op.class_row(np.array([0, 1, 2]), vmean, vmin, vmax, thr, slope)
    assert r['n'] == 3 and r['v_min'] == -70. and r['v_median'] == -30. and r['v_max'] == -20.
    assert r['release_at_mean'] == pytest.approx(.5) and r['swing_max'] == pytest.approx(11.) and r['swing_median'] == pytest.approx(2.)
    assert op.class_row(np.array([], int), vmean, vmin, vmax, thr, slope) is None

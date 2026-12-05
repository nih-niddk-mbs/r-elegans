import numpy as np
import pytest

from scripts import stop_timecourse as st


def toy():
    t = (np.arange(1200) + 1)*.05                                   # 60 s
    decay = np.exp(-np.maximum(t - 40., 0.)/2.)
    angles = (.1*np.sin(2*np.pi*1.8*t)*decay)[:, None]*np.ones((1, 3))
    return t, angles, np.where(t < 41., .65, .27), np.where(t < 41., -20., -1.)


def test_per_second_reports_gate_voltage_and_decaying_joint_range():
    t, angles, h, v = toy()
    rows = st.per_second(t, angles, h, v, start=38., stop=50.)
    assert rows[0][0] == 38. and rows[0][1] == pytest.approx(.65) and rows[-1][1] == pytest.approx(.27)
    assert rows[2][3] > rows[8][3] > rows[11][3] and rows[3][4] >= rows[3][3]


def test_settled_time_is_the_first_time_the_range_to_the_end_stays_below_the_threshold():
    t, angles, _, _ = toy()
    s = st.settled_time(t, angles, threshold=1e-4)
    # amplitude 0.1 exp(-(t-40)/2) falls below 5e-5 (range 1e-4) at 40 + 2 ln(2000) ~ 55.2 s
    assert s == pytest.approx(40. + 2.*np.log(2000.), abs=1.0)
    assert st.settled_time(t, np.zeros_like(angles)) == pytest.approx(40.05, abs=.06)


def test_rest_range_is_the_joint_range_inside_the_window_only():
    t, angles, _, _ = toy()
    r = st.rest_range(t, angles, 48., 58.)
    expected = float(np.ptp(angles[(t >= 48.) & (t < 58.)], axis=0).max())
    assert r == pytest.approx(expected) and 0. < r < st.rest_range(t, angles, 40., 50.)

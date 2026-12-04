import numpy as np
import pytest

from scripts import cue_responders as cr


def test_top_responders_returns_signed_peaks_inside_the_window_only():
    T, N = 50, 4
    diff = np.zeros((T, N))
    diff[10, 1] = -5.       # t = 2.2 s
    diff[20, 2] = 3.        # t = 4.2 s
    diff[45, 0] = 99.       # outside the window
    top = cr.top_responders(diff, (2., 5.), ['A', 'B', 'C', 'D'], k=2)
    assert [r['name'] for r in top] == ['B', 'C'] and top[0]['peak_mV'] == -5. and top[0]['t_peak_s'] == pytest.approx(2.2) and top[1]['t_peak_s'] == pytest.approx(4.2)


def test_sign_balance_counts_the_mean_direction_of_the_response():
    diff = np.zeros((20, 3))
    diff[:, 0] = 1.
    diff[:, 1] = -2.
    b = cr.sign_balance(diff, (0., 4.))
    assert b['positive'] == 1 and b['negative'] == 1 and b['mean_abs_mV'] == pytest.approx(1.)

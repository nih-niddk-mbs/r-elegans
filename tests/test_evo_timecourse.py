import numpy as np
import pytest

from scripts import evo_timecourse as et
from scripts import peptide_evolve as pe


def fake_metrics():
    return dict(
        on=[dict(window=[30., 40.], passed=False, frequency_hz=[1.8, 1.8, None], amplitudes=[.004, .04, .0], amplitude_floor=[.003, .03, .01], maximum_interpeak_gap_s=[.7, .9, 3.2]),
            dict(window=[68., 78.], passed=True, frequency_hz=[1.9, 1.9, 1.9], amplitudes=[.004, .04, .02], amplitude_floor=[.003, .03, .01], maximum_interpeak_gap_s=[.6, .6, .6])],
        off=[dict(window=[48., 58.], maximum_raw_joint_range_rad=1.5e-4, passed=False)])


def test_describe_windows_reports_pass_frequency_amplitude_floor_gap_and_rest_range():
    lines = et.describe_windows(fake_metrics())
    assert len(lines) == 3 and 'FAIL' in lines[0] and 'PASS' in lines[1] and 'FAIL' in lines[2]
    assert '1.80/1.80/-' in lines[0] and 'longest interpeak gap 3.20 s' in lines[0] and '0.000/0.010' in lines[0]
    assert '1.50e-04' in lines[2]


def test_control_values_cover_every_coordinate_of_a_space_with_neutral_settings():
    for key, space in pe.SPACES.items():
        vals = et.control_values(space)
        assert set(vals) == {d[0] for d in space.dims}
        assert all(v == 0. for n, v in vals.items() if n.startswith('g_')) and all(v == 1. for n, v in vals.items() if n.startswith('s_'))

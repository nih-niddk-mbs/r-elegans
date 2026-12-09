import numpy as np
import pytest

from scripts import wave_diagnose as wd


def traveling(lag, amplitude=.1, seconds=60., dt=.002, frequency=.4, n=11):
    t = np.arange(int(seconds/dt))[:, None]*dt
    j = np.arange(n)[None, :]
    return amplitude*np.cos(2*np.pi*frequency*t + lag*j)


def test_spectrum_peaks_find_the_dominant_frequency_and_the_slow_one_below_the_search_band():
    q = traveling(.5, frequency=.3) + .5*traveling(.2, frequency=1.9)
    peaks = wd.spectrum_peaks(q, .002)
    assert peaks[0][0] == pytest.approx(.3, abs=.02) and peaks[0][1] > .7
    assert any(abs(f - 1.9) < .03 for f, _ in peaks)


def test_joint_profile_recovers_amplitude_phase_difference_and_lag():
    q = traveling(.5, amplitude=.08, frequency=.4)
    prof = wd.joint_profile(q[::5], .01, .4)
    assert np.allclose(prof['amplitude'], .08, atol=.003) and np.allclose(prof['phase_diff'], .5, atol=.03)
    assert prof['lag'] == pytest.approx(np.sin(.5), abs=.03)
    assert wd.joint_profile(traveling(0.), .002, .4)['lag'] == pytest.approx(0., abs=.02)


def test_kinematic_displacement_of_a_head_to_tail_wave_is_forward_and_matches_the_prescribed_wave_ceiling():
    import jax.numpy as jnp
    from r_elegans.body.calibration import physical_muscle_body_params
    from r_elegans.body.mechanics import prescribed_traveling_wave
    body = physical_muscle_body_params(12, medium='liquid').mechanics
    dt, freq, cycles = .002, 1.8, 4
    t = np.arange(int(cycles/freq/dt))*dt
    q = np.stack([np.asarray(prescribed_traveling_wave(jnp.asarray(tt), 11, amplitude=.15, frequency=freq, waves_along_body=-1.0)[0]) for tt in t])
    axial, lateral = wd.kinematic_displacement(q, dt, body)
    assert axial/cycles == pytest.approx(.0132, rel=.25) and axial > 0
    backward = np.stack([np.asarray(prescribed_traveling_wave(jnp.asarray(tt), 11, amplitude=.15, frequency=freq, waves_along_body=1.0)[0]) for tt in t])
    assert wd.kinematic_displacement(backward, dt, body)[0] < 0


def test_cell_spectra_separate_a_slow_swing_from_fast_activity_inside_a_chunk():
    t = np.arange(30000)*.002
    v = np.stack([30.*np.sin(2*np.pi*.15*t), 30.*np.sin(2*np.pi*2.*t + .3)], axis=1)
    c = v.reshape(300, 100, 2)
    f, slow, inner = wd.cell_spectra(c.min(axis=1), c.max(axis=1), .2)
    assert f[0] == pytest.approx(.15, abs=.02) and slow[0] > 50. and inner[0] < 10.
    assert inner[1] > 20.

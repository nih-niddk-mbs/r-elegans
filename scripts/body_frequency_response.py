"""E233: what muscle drive does the body need at each frequency? A body-only frequency response, no neurons, no search.

The muscle-driven liquid body of the rollouts (`physical_muscle_body_params(12, medium='liquid')`: first-order muscle activation, overdamped bend balance with elastic, viscous and fluid drag moments, joint limit) is driven by the prescribed bounded anti-phase dorsal/ventral commands of `prescribed_muscle_wave`
(every joint with the same activation amplitude, one wavelength along the body, both directions) at a grid of frequencies and two activation amplitudes. For the window 10-50 s (40 s, a whole number of cycles for every frequency of the default grid) it reports the amplitude of the 11 joints at the drive frequency (mean and largest), their lag proxy, the net axial displacement per cycle and per second (body lengths) and the gain relative to the lowest frequency.
From the linear gain (amplitude 0.3) it also reports the activation amplitude that a perfect travelling wave needs for a mean joint amplitude of 0.10 and 0.15 rad (a value above 1 cannot be reached with commands bounded to [0, 1]).
Question: is the body or the muscle activation a limit for a wave at the gait band (1.5-2.1 Hz) when the cord was able to produce the wave of 0.12-0.18 Hz? Read-only; nothing is fitted.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from scripts import cord_evolve as ce
from scripts import gradient_fit as gf
from scripts import wave_diagnose as wd

FREQUENCIES = (.1, .15, .2, .3, .5, .8, 1.2, 1.8, 2.5)
AMPLITUDES = (.3, 1.)
WAVES = (1., -1.)
WINDOW = (10., 50.)


def response(params, frequency, amplitude, waves, seconds=50., window=WINDOW, dt=gf.DT):
    """Joint amplitudes (rad) at the drive frequency, lag proxy and net axial displacement (body lengths) of the muscle-driven body for a prescribed bounded wave of commands."""
    from r_elegans.body.actuation import simulate_muscle_wave
    _, traj = simulate_muscle_wave(params, num_segments=12, steps=int(round(seconds/dt)), dt=dt, amplitude=amplitude, frequency=frequency, waves_along_body=waves)
    a, b = (int(round(w/dt)) for w in window)
    q = np.asarray(traj.joint_angles, float)[a:b]
    prof = wd.joint_profile(q[::5], dt*5, frequency)
    axial, lateral = ce.axial_displacement(np.asarray(traj.position, float)[a:b], np.asarray(traj.heading, float)[a:b], ce.body_length_m())
    length = window[1] - window[0]
    return dict(frequency=float(frequency), amplitude=float(amplitude), waves=float(waves), joint_mean=float(prof['amplitude'].mean()), joint_max=float(prof['amplitude'].max()), lag=float(prof['lag']),
                axial_per_cycle=axial/(frequency*length), axial_BL_s=axial/length, lateral_BL_s=lateral/length)


def required_activation(joint_mean_low, amplitude_low, target):
    """Activation amplitude that gives a mean joint amplitude `target` (rad) from the linear gain of one low-amplitude run."""
    return float(target*amplitude_low/max(joint_mean_low, 1e-12))


def main():
    from r_elegans.body.calibration import physical_muscle_body_params
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--frequencies', default=','.join(str(f) for f in FREQUENCIES))
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    freqs = [float(f) for f in a.frequencies.split(',')]
    params = physical_muscle_body_params(12, medium='liquid')
    print('body: activation time constant %.3f s, max joint angle %.3f rad, bending stiffness %.3g N m/rad, internal damping %.3g N m s/rad, muscle moment scale %.3g N m' % (
        float(params.activation_time_constant), float(params.max_joint_angle), float(params.bending_stiffness), float(params.bending_damping), float(params.muscle_moment_scale)), flush=True)
    rows = [response(params, f, amp, w) for w in WAVES for amp in AMPLITUDES for f in freqs]
    for r in rows:
        low = next(x for x in rows if x['amplitude'] == r['amplitude'] and x['waves'] == r['waves'] and x['frequency'] == freqs[0])
        print('waves %+.0f amplitude %.1f f %.2f Hz: joint amplitude mean %.3f max %.3f (gain x%.2f of %.2f Hz) lag %+.3f axial %+.5f BL/cycle %+.5f BL/s' % (
            r['waves'], r['amplitude'], r['frequency'], r['joint_mean'], r['joint_max'], r['joint_mean']/max(low['joint_mean'], 1e-12), freqs[0], r['lag'], r['axial_per_cycle'], r['axial_BL_s']), flush=True)
    for w in WAVES:
        print('activation amplitude for a perfect wave (waves %+.0f; linear gain from amplitude %.1f; above 1 = unreachable):' % (w, AMPLITUDES[0]))
        for f in freqs:
            low = next(x for x in rows if x['amplitude'] == AMPLITUDES[0] and x['waves'] == w and x['frequency'] == f)
            print('   %.2f Hz: 0.10 rad needs %.2f, 0.15 rad needs %.2f' % (f, required_activation(low['joint_mean'], AMPLITUDES[0], .10), required_activation(low['joint_mean'], AMPLITUDES[0], .15)))
    (a.out_dir/'body-frequency-response.json').write_text(json.dumps(rows))
    return 0


if __name__ == '__main__':
    sys.exit(main())

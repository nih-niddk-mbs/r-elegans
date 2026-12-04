"""E157: how far do the actual cues push the state toward the basin boundary? The cue path projected on the rest-to-cycle axis, in the protocol worlds.

The reduced state (as in E155: all floating leaves except time, position, heading) is projected on the axis from the rest fixed point R to the centroid c of the 8 phase states of the running cycle:
lambda(x) = <x - R, c - R> / |c - R|^2 (0 at rest, about 1 on the cycle). The boundary on this axis is taken from the E155 basin scan: for each phase, the midpoint between the last lambda that ended at rest and the first that ended running,
projected on the centroid axis. For each world the state is recorded every 0.2 s and lambda(t) and the neuron voltage block are saved.
Worlds: nominal (stop cue 40-42 s, start cue 58-60 s), stop-blocked (start cue only, from the running state), start-blocked (stop cue only), no-cue. Summary per world: lambda extremes in the stop window (38-52 s) and the start window (58-72 s).
Nothing is fitted; this measures what the cues do in the base network.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from scripts import attractor_probe as ap
from scripts import gradient_fit as gf

DT, CHUNK = gf.DT, gf.CHUNK
WORLDS = ('nominal', 'stop-blocked', 'start-blocked', 'no-cue')
WINDOWS = {'stop': (38., 52.), 'start': (58., 72.)}


def axis_coordinate(x, R, c):
    d = c - R
    return float((x - R)@d/(d@d))


def boundary_lambda(R, Cs, lambdas, axis_outcomes):
    """Boundary position on the centroid axis: per phase the midpoint of the interval between the last rest and the first running lambda, projected on the axis; returns (mean, list)."""
    c = np.mean(Cs, axis=0)
    vals = []
    for C, outcomes in zip(Cs, axis_outcomes):
        first = next((i for i, o in enumerate(outcomes) if o == 'running' and all(p == 'running' for p in outcomes[i:])), None)
        mid = 1. if first is None else (.5*(lambdas[first - 1] + lambdas[first]) if first > 0 else 0.)
        vals.append(axis_coordinate(R + mid*(C - R), R, c))
    return float(np.mean(vals)), vals


def summarise(t, lam, windows=WINDOWS):
    t, lam = np.asarray(t), np.asarray(lam)
    out = {}
    for name, (a, b) in windows.items():
        m = (t >= a) & (t < b)
        out[name] = dict(max=float(lam[m].max()), t_max=float(t[m][lam[m].argmax()]), min=float(lam[m].min()), t_min=float(t[m][lam[m].argmin()]), start=float(lam[m][0]))
    return out


def record_world(env, world, base_params, split, R, c, seconds, volt_index):
    import jax.numpy as jnp
    gains = jnp.asarray(env['gains'])
    run = env['make_run'](world)
    chunk = gf.make_chunker(run.liquid_step, gains)
    state = run.start_state()
    t, lam, volts = [], [], []
    for i in range(1, int(round(seconds/(CHUNK*DT))) + 1):
        state, _, _ = chunk(state, base_params)
        x = np.asarray(split.pack(state))
        t.append(i*CHUNK*DT)
        lam.append(axis_coordinate(x, R, c))
        volts.append(x[volt_index[0]:volt_index[1]])
    return np.asarray(t), np.asarray(lam), np.asarray(volts)


def run(env, out_dir, seconds, worlds=WORLDS, windows=WINDOWS):
    template = env['run'].start_state()
    states, _ = gf.load_states(out_dir/'attractor_states.npz', template, names=('rest', 'running'))
    phases, _ = gf.load_states(out_dir/'cycle_phases.npz', template, names=tuple(f'ph{k}' for k in range(ap.PHASES)))
    split = ap.float_split(states['rest'])
    R = np.asarray(split.pack(states['rest']))
    Cs = [np.asarray(split.pack(phases[f'ph{k}'])) for k in range(ap.PHASES)]
    c = np.mean(Cs, axis=0)
    basin = json.loads((out_dir/'basin.json').read_text())
    lam_b, lam_b_by_phase = boundary_lambda(R, Cs, list(ap.LAMBDAS), [basin['axis'][f'ph{k}']['outcomes'] for k in range(ap.PHASES)])
    seg = [s for s in split.segments if 'voltage_mV' in s[0]]
    volt_index = (seg[0][1], seg[0][2]) if seg else (0, 0)
    lams_c = [axis_coordinate(C, R, c) for C in Cs]
    cycle_range = [float(min(lams_c)), float(max(lams_c))]
    out = dict(boundary_lambda=lam_b, boundary_lambda_by_phase=lam_b_by_phase, cycle_lambda_range=cycle_range,
               voltage_segment=seg[0][0] if seg else None, worlds={})
    arrays = {}
    for world in worlds:
        t, lam, volts = record_world(env, world, env['params0'], split, R, c, seconds, volt_index)
        out['worlds'][world] = dict(summary=summarise(t, lam, windows), t=t.tolist(), lam=lam.tolist())
        arrays[f'{world}_volt'] = volts
        print(world, json.dumps(out['worlds'][world]['summary']), flush=True)
    arrays['rest_volt'] = R[volt_index[0]:volt_index[1]]
    np.savez_compressed(out_dir/'cue_paths.npz', **arrays)
    (out_dir/'cue_paths.json').write_text(json.dumps(out))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--attractor-dir', type=Path, required=True)
    p.add_argument('--seconds', type=float, default=75.)
    a = p.parse_args()
    from scripts import benchmark_gpu_rollout as bg
    env = bg.setup(a.run_dir)
    res = run(env, a.attractor_dir, a.seconds)
    print('boundary lambda', res['boundary_lambda'], 'cycle range', res['cycle_lambda_range'], flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())

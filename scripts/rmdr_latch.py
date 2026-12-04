"""E160: the RMDR latch. One neuron, one slow gate: how far do the cues move it, and where is its threshold?

E159 found that swapping RMDR's state (or only the slow gate of index 4, the SHK-1 inactivation gate, tau 1.4 s, at all neurons) between the rest state and the cycle switches the network in 8 of 8 phases.
This script measures that coordinate directly.
  trajectory  RMDR voltage, calcium and its 35 gates every 0.2 s in the protocol worlds (nominal, stop-blocked, start-blocked, no-cue): where the stop and start cues move the gate relative to its rest and cycle values.
  threshold   only the chosen gate of the chosen neuron moved a fraction f of the way between its rest and its cycle value (to_running: in the rest state towards the cycle phase value; to_rest: in the cycle phase towards the rest value),
              60 s no-cue runs, f = 0 .. 1.25 in steps of .05, 8 phases: the smallest f from which every larger f gives the target outcome, per phase.
Nothing is fitted. The reduced state excludes time, position and heading (E155).
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from scripts import attractor_probe as ap
from scripts import boundary_dissection as bd
from scripts import gradient_fit as gf

DT, CHUNK = gf.DT, gf.CHUNK
WORLDS = ('nominal', 'stop-blocked', 'start-blocked', 'no-cue')
FS = tuple(round(float(x), 3) for x in np.arange(0., 1.2501, .05))
WINDOWS = {'stop': (38., 52.), 'start': (58., 72.)}


def gate_flat_index(split, n, neuron, column):
    """Flat reduced-state index of gates[neuron, column] for a (n, G) gate leaf."""
    for (name, a, b), shape in zip(split.segments, split.shapes):
        if len(shape) == 2 and shape[0] == n and 'gates' in name:
            return a + neuron*shape[1] + column
    raise ValueError('No (neurons, gates) leaf found')


def scan_starts(R, Cs, index, fs=FS):
    starts, labels = [], []
    for k, C in enumerate(Cs):
        for f in fs:
            x = R.copy()
            x[index] = R[index] + f*(C[index] - R[index])
            y = C.copy()
            y[index] = C[index] + f*(R[index] - C[index])
            starts.extend([x, y])
            labels.extend([[k, f, 'to_running'], [k, f, 'to_rest']])
    return np.stack(starts), labels


def thresholds(labels, outcomes, fs=FS):
    """Per phase and direction the smallest f from which all larger f give the target outcome (running for to_running, rest for to_rest); None if the last f does not."""
    by = {}
    for (k, f, d), o in zip(labels, outcomes):
        by.setdefault((d, k), {})[f] = o
    out = {}
    for (d, k), row in by.items():
        target = 'running' if d == 'to_running' else 'rest'
        star = None
        for f in fs[::-1]:
            if row[f] != target:
                break
            star = f
        out.setdefault(d, {})[k] = star
    return out


def record(env, world, split, n, neuron, seconds):
    import jax.numpy as jnp
    gains = jnp.asarray(env['gains'])
    run = env['make_run'](world)
    chunk = gf.make_chunker(run.liquid_step, gains)
    state = run.start_state()
    t, volt, calcium, gates = [], [], [], []
    for i in range(1, int(round(seconds/(CHUNK*DT))) + 1):
        state, _, _ = chunk(state, env['params0'])
        brain = state.brain_body.brain
        t.append(i*CHUNK*DT)
        volt.append(float(brain.voltage_mV[neuron]))
        calcium.append(float(brain.calcium_uM[neuron]))
        gates.append(np.asarray(brain.gates[neuron]))
    return np.asarray(t), np.asarray(volt), np.asarray(calcium), np.asarray(gates)


def trajectory(env, out_dir, neuron_name='RMDR', column=4, seconds=75.):
    ids = list(env['masks']['ids'])
    neuron = ids.index(neuron_name)
    rest, split, R, Cs, ref = bd.load(env, out_dir)
    idx = gate_flat_index(split, len(ids), neuron, column)
    out = dict(neuron=neuron_name, column=column, rest_value=float(R[idx]), cycle_values=[float(C[idx]) for C in Cs], worlds={})
    arrays = {}
    for world in WORLDS:
        t, v, ca, g = record(env, world, split, len(ids), neuron, seconds)
        arrays[f'{world}_t'], arrays[f'{world}_volt'], arrays[f'{world}_ca'], arrays[f'{world}_gates'] = t, v, ca, g
        h = g[:, column]
        summary = {}
        for name, (a, b) in WINDOWS.items():
            m = (t >= a) & (t < b)
            summary[name] = dict(gate_min=float(h[m].min()), gate_max=float(h[m].max()), volt_min=float(v[m].min()), volt_max=float(v[m].max()), ca_max=float(ca[m].max()))
        out['worlds'][world] = summary
        print(world, json.dumps(summary), flush=True)
    np.savez_compressed(out_dir/'rmdr_trajectory.npz', **arrays)
    (out_dir/'rmdr_trajectory.json').write_text(json.dumps(out, indent=1))
    return out


def threshold(env, out_dir, neuron_name='RMDR', column=4, seconds=60.):
    ids = list(env['masks']['ids'])
    neuron = ids.index(neuron_name)
    rest, split, R, Cs, ref = bd.load(env, out_dir)
    idx = gate_flat_index(split, len(ids), neuron, column)
    X, labels = scan_starts(R, Cs, idx)
    outcomes, ptps = bd.run_starts(env, rest, split, X, ref, seconds)
    out = dict(neuron=neuron_name, column=column, rest_value=float(R[idx]), cycle_values=[float(C[idx]) for C in Cs], thresholds=thresholds(labels, outcomes),
               outcomes={f'{d}@{k}': [o for (kk, f, dd), o in zip(labels, outcomes) if kk == k and dd == d] for d in ('to_running', 'to_rest') for k in range(len(Cs))}, fs=FS)
    (out_dir/'rmdr_threshold.json').write_text(json.dumps(out, indent=1))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--attractor-dir', type=Path, required=True)
    p.add_argument('--stage', choices=['trajectory', 'threshold'], required=True)
    p.add_argument('--neuron', default='RMDR')
    p.add_argument('--column', type=int, default=4)
    a = p.parse_args()
    from scripts import benchmark_gpu_rollout as bg
    env = bg.setup(a.run_dir)
    if a.stage == 'trajectory':
        out = trajectory(env, a.attractor_dir, a.neuron, a.column)
        print('rest value', out['rest_value'], 'cycle values', [round(v, 4) for v in out['cycle_values']])
    else:
        out = threshold(env, a.attractor_dir, a.neuron, a.column)
        print('rest value', out['rest_value'], 'cycle values', [round(v, 4) for v in out['cycle_values']])
        print('thresholds f* (smallest fraction from which all larger fractions switch), by phase:')
        for d, row in out['thresholds'].items():
            print(' ', d, row)
    return 0


if __name__ == '__main__':
    sys.exit(main())

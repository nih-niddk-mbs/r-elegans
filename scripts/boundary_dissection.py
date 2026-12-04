"""E159: dissect the basin boundary between the rest fixed point and the running cycle. Which part of the state keeps each attractor stable?

Two experiments, both 30 s no-cue runs from constructed starting states, classified as in E155 (running above half the running swing in the last 5 s, rest below 1e-3 rad):
  decomposition  start = R + a (c - R) + b (C_k - c), a and b in 0, .25, .5, .75, 1, for the 8 cycle phases C_k with centroid c and rest state R:
                 a is the share of the mean (slow) shift, b the share of the oscillation around the cycle mean. Output: running count (of 8 phases) per (a, b).
  transplant     a leaf (or a group of leaves) of the rest state replaced by its value at a cycle phase (to_running: does the network start?) and a leaf of the cycle phase replaced by its rest value
                 (to_rest: does the network stop?), for every floating leaf and for the groups brain and non-brain. Output: running count of 8 for to_running, rest count of 8 for to_rest.
Hypotheses this separates: an oscillation-amplitude gate (a fold of limit cycles) needs b; a slow-variable memory needs a or particular leaves; a neuron-body feedback loop shows up as the non-brain group.
Nothing is fitted. The reduced state excludes time, position and heading (E155).
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from scripts import attractor_probe as ap
from scripts import benchmark_gpu_rollout as bg
from scripts import gradient_fit as gf

DT, CHUNK = gf.DT, gf.CHUNK
GRID = (0., .25, .5, .75, 1.)
GROUPS = {'brain': lambda n: '.brain.' in n, 'non_brain': lambda n: '.brain.' not in n}


def decomposition_starts(R, Cs, a_grid=GRID, b_grid=GRID):
    c = np.mean(Cs, axis=0)
    starts, labels = [], []
    for k, C in enumerate(Cs):
        for a in a_grid:
            for b in b_grid:
                starts.append(R + a*(c - R) + b*(C - c))
                labels.append((k, a, b))
    return np.stack(starts), labels


def decomposition_table(labels, outcomes, a_grid=GRID, b_grid=GRID):
    table = {}
    for (k, a, b), o in zip(labels, outcomes):
        table.setdefault((a, b), 0)
        table[(a, b)] += int(o == 'running')
    return [[table[(a, b)] for b in b_grid] for a in a_grid]


def transplant_starts(R, Cs, segments, groups=GROUPS):
    """Starting states with one leaf or group swapped between the attractors; returns (starts, labels) with label (item, phase, direction)."""
    items = [(n, [(a, b)]) for n, a, b in segments]
    for g, pred in groups.items():
        idx = [(a, b) for n, a, b in segments if pred(n)]
        if idx:
            items.append((f'group:{g}', idx))
    starts, labels = [], []
    for name, idx in items:
        for k, C in enumerate(Cs):
            x = R.copy()
            y = C.copy()
            for a, b in idx:
                x[a:b] = C[a:b]
                y[a:b] = R[a:b]
            starts.extend([x, y])
            labels.extend([(name, k, 'to_running'), (name, k, 'to_rest')])
    return np.stack(starts), labels


def transplant_table(labels, outcomes):
    table = {}
    for (name, k, direction), o in zip(labels, outcomes):
        row = table.setdefault(name, dict(to_running=0, to_rest=0))
        row[direction] += int(o == ('running' if direction == 'to_running' else 'rest'))
    return table


def run_starts(env, base, split, X, ref_ptp, seconds, batch=128):
    import jax
    import jax.numpy as jnp
    gains = jnp.asarray(env['gains'])
    chunk = bg.batched_chunk(env['make_run']('no-cue').liquid_step, record=(1,))
    per = int(round(5./(CHUNK*DT)))
    outcomes, ptps = [], []
    for i0 in range(0, len(X), batch):
        part = np.asarray(X[i0:i0 + batch])
        nb = len(part)
        state = jax.vmap(lambda x: split.unpack(x, base))(jnp.asarray(part))
        params = bg.broadcast_tree(env['params0'], nb)
        gains_b = jnp.broadcast_to(gains, (nb, 3))
        buf = []
        for i in range(1, int(round(seconds/(CHUNK*DT))) + 1):
            state, o = chunk(state, params, gains_b)
            buf = (buf + [np.asarray(o[0])])[-per:]
        a = np.concatenate(buf, axis=1)
        ptp = (a.max(axis=1) - a.min(axis=1)).max(axis=1)
        ptps.extend(ptp.tolist())
        outcomes.extend(str(x) for x in ap.classify(ptp, ref_ptp))
        print('starts', min(i0 + batch, len(X)), 'of', len(X), flush=True)
    return outcomes, np.asarray(ptps)


def load(env, attractor_dir):
    template = env['run'].start_state()
    rest = gf.load_states(attractor_dir/'attractor_states.npz', template, names=('rest',))[0]['rest']
    phases = gf.load_states(attractor_dir/'cycle_phases.npz', template, names=tuple(f'ph{k}' for k in range(ap.PHASES)))[0]
    split = ap.float_split(rest)
    R = np.asarray(split.pack(rest))
    Cs = [np.asarray(split.pack(phases[f'ph{k}'])) for k in range(ap.PHASES)]
    ref = json.loads((attractor_dir/'persist.json').read_text())['running'][-1]['ptp_max_rad']
    return rest, split, R, Cs, ref


def decomposition(env, attractor_dir, seconds=30.):
    rest, split, R, Cs, ref = load(env, attractor_dir)
    X, labels = decomposition_starts(R, Cs)
    outcomes, ptps = run_starts(env, rest, split, X, ref, seconds)
    out = dict(a_grid=GRID, b_grid=GRID, running_of_8=decomposition_table(labels, outcomes))
    (attractor_dir/'dissect_decomposition.json').write_text(json.dumps(out, indent=1))
    return out


def transplant(env, attractor_dir, seconds=30.):
    rest, split, R, Cs, ref = load(env, attractor_dir)
    X, labels = transplant_starts(R, Cs, split.segments)
    outcomes, ptps = run_starts(env, rest, split, X, ref, seconds)
    table = transplant_table(labels, outcomes)
    out = dict(table=table, sizes={n: b - a for n, a, b in split.segments})
    (attractor_dir/'dissect_transplant.json').write_text(json.dumps(out, indent=1))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--attractor-dir', type=Path, required=True)
    p.add_argument('--stage', choices=['decomposition', 'transplant'], required=True)
    p.add_argument('--seconds', type=float, default=30.)
    a = p.parse_args()
    env = bg.setup(a.run_dir)
    if a.stage == 'decomposition':
        out = decomposition(env, a.attractor_dir, a.seconds)
        print('running count of 8 phases; rows a (mean shift) 0..1, columns b (oscillation) 0..1')
        for a_, row in zip(GRID, out['running_of_8']):
            print('a=%.2f' % a_, row)
    else:
        out = transplant(env, a.attractor_dir, a.seconds)
        for name, r in sorted(out['table'].items(), key=lambda kv: -(kv[1]['to_running'] + kv[1]['to_rest'])):
            print('%-60s size=%6d to_running=%d/8 to_rest=%d/8' % (name[:60], out['sizes'].get(name, 0), r['to_running'], r['to_rest']))
    return 0


if __name__ == '__main__':
    sys.exit(main())

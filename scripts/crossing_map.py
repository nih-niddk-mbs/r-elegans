"""E156: where is the basin boundary in the directions the cues can reach? Minimal membrane-voltage kick per neuron that moves a state across the boundary.

For each neuron, both signs and a few kick sizes (mV added to that neuron's voltage at t=0, everything else unchanged), the state is run 20 s with no cue and classified by the peak joint swing of the last 5 s
(running above half the running reference, rest below 1e-3 rad, otherwise undecided). 'start' kicks the stopped state (outcome of interest: running), 'stop' kicks the running state at phase 0 (outcome: rest).
Groups (several neurons kicked together with signs) include the E144 dose-map directions for start (RIS, RIVR, RMDL excited, RMDR inhibited). The kick is an instantaneous pulse, not a conductance injection
of finite duration; the table says which directions are near the boundary and by how much, not how large a cue must be. Nothing is fitted.
"""
import argparse
import dataclasses
import json
from pathlib import Path
import sys

import numpy as np

from scripts import attractor_probe as ap
from scripts import benchmark_gpu_rollout as bg
from scripts import gradient_fit as gf

DT, CHUNK = gf.DT, gf.CHUNK
MAGNITUDES = (2., 5., 10., 20., 40.)
GROUPS = {'start_dose_map': {'RIS': 1., 'RIVR': 1., 'RMDL': 1., 'RMDR': -1.}, 'RMDR_excite': {'RMDR': 1.}, 'RIS_RIVR_excite': {'RIS': 1., 'RIVR': 1.}}


def kicked_batch(base, kicks):
    """base state broadcast to len(kicks) with the neuron voltages shifted by kicks (batch, neurons) in mV."""
    import jax.numpy as jnp
    st = bg.broadcast_tree(base, len(kicks))
    brain = st.brain_body.brain
    shifted = brain.voltage_mV + jnp.asarray(kicks, dtype=brain.voltage_mV.dtype)
    brain = brain._replace(voltage_mV=shifted) if hasattr(brain, '_replace') else dataclasses.replace(brain, voltage_mV=shifted)
    return st._replace(brain_body=st.brain_body._replace(brain=brain))


def make_cases(n_neurons, names, magnitudes=MAGNITUDES, groups=GROUPS):
    """List of (label, kick vector) for every neuron x sign x magnitude and every group x sign x magnitude."""
    cases = []
    for i in range(n_neurons):
        for sign in (1., -1.):
            for m in magnitudes:
                k = np.zeros(n_neurons)
                k[i] = sign*m
                cases.append(dict(kind='neuron', neuron=i, name=names[i], sign=sign, mag=m, kick=k))
    index = {n: i for i, n in enumerate(names)}
    for g, members in groups.items():
        if not all(n in index for n in members):
            continue
        for sign in (1., -1.):
            for m in magnitudes:
                k = np.zeros(n_neurons)
                for n, s in members.items():
                    k[index[n]] = sign*s*m
                cases.append(dict(kind='group', name=g, sign=sign, mag=m, kick=k))
    return cases


def run_cases(env, base, cases, ref_ptp, seconds, batch=256):
    """Outcome class and final swing for each case."""
    import jax.numpy as jnp
    gains = jnp.asarray(env['gains'])
    run = env['make_run']('no-cue')
    chunk = bg.batched_chunk(run.liquid_step, record=(1,))
    per = int(round(5./(CHUNK*DT)))
    out = []
    for i0 in range(0, len(cases), batch):
        part = cases[i0:i0 + batch]
        nb = len(part)
        state = kicked_batch(base, np.stack([c['kick'] for c in part]))
        params = bg.broadcast_tree(env['params0'], nb)
        gains_b = jnp.broadcast_to(gains, (nb, 3))
        buf = []
        for i in range(1, int(round(seconds/(CHUNK*DT))) + 1):
            state, o = chunk(state, params, gains_b)
            buf.append(np.asarray(o[0]))
            buf = buf[-per:]
        a = np.concatenate(buf, axis=1)
        ptp = (a.max(axis=1) - a.min(axis=1)).max(axis=1)
        out.extend(zip(ap.classify(ptp, ref_ptp), ptp))
        print('cases', min(i0 + batch, len(cases)), 'of', len(cases), flush=True)
    return out


def summarise(cases, results, want, magnitudes=MAGNITUDES):
    """Per neuron/group: smallest magnitude (per sign) whose outcome is the wanted one, and the final swings."""
    table = {}
    for c, (o, ptp) in zip(cases, results):
        key = f"{c['kind']}:{c['name']}"
        row = table.setdefault(key, dict(name=c['name'], kind=c['kind'], threshold={'+': None, '-': None}, outcomes={'+': {}, '-': {}}))
        s = '+' if c['sign'] > 0 else '-'
        row['outcomes'][s][str(c['mag'])] = [str(o), float(ptp)]
        if o == want and (row['threshold'][s] is None or c['mag'] < row['threshold'][s]):
            row['threshold'][s] = c['mag']
    return table


def ranked(table):
    def best(r):
        v = [t for t in r['threshold'].values() if t is not None]
        return min(v) if v else np.inf
    return sorted(table.values(), key=best)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--attractor-dir', type=Path, required=True)
    p.add_argument('--direction', choices=['start', 'stop'], required=True)
    p.add_argument('--seconds', type=float, default=20.)
    p.add_argument('--batch', type=int, default=256)
    a = p.parse_args()
    env = bg.setup(a.run_dir)
    template = env['run'].start_state()
    name, path = ('rest', 'attractor_states.npz') if a.direction == 'start' else ('ph0', 'cycle_phases.npz')
    base = gf.load_states(a.attractor_dir/path, template, names=(name,))[0][name]
    ref = json.loads((a.attractor_dir/'persist.json').read_text())['running'][-1]['ptp_max_rad']
    n = int(base.brain_body.brain.voltage_mV.shape[0])
    ids = list(env['masks']['ids'])
    names = ids if len(ids) == n else [str(i) for i in range(n)]
    cases = make_cases(n, names)
    want = 'running' if a.direction == 'start' else 'rest'
    results = run_cases(env, base, cases, ref, a.seconds, a.batch)
    table = summarise(cases, results, want)
    (a.attractor_dir/f'crossing_{a.direction}.json').write_text(json.dumps(dict(direction=a.direction, want=want, magnitudes_mV=MAGNITUDES, ranking=ranked(table)), indent=1))
    for r in ranked(table)[:30]:
        print(r['kind'], r['name'], r['threshold'], flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())

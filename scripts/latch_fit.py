"""E163: gradient fit of the RMDR latch. The slow SHK-1 inactivation gate of RMDR (gate index 4) is the objective, from short cue-response segments.

E159-E162: the switch between the stopped state and the running cycle is carried by RMDR's gate h = gates[RMDR, 4]: rest 0.27, cycle 0.64-0.69, start threshold about 0.53 (from rest), stop threshold about 0.60 (from the cycle);
the diacetyl cue does not move h at rest and brings it to 0.604 on the running worm. Here h is a continuous objective:
  start  nominal world from the stopped state at 57.4 s: mean h over 60-61 s (just after the diacetyl cue) must reach H_START = 0.62                           (objective, weight 1)
  runh   stop-blocked world from the running state: the minimum of h over 58-66 s must stay at or above H_RUN = 0.64                                           (objective, weight 1)
  hold   start-blocked world from the stopped state: h over 58-66 s must not exceed H_HOLD = 0.40 (no spontaneous revival)                                      (guard)
  stop   nominal world from the state at 40 s: mean h over 50-52 s must stay below H_STOP = 0.40 (the NaCl cue still collapses the gate)                        (guard)
  nocue  no-cue world from the running state: joint amplitude and gait frequency band as in E154                                                               (guards)
Parameters: existing chemical edges only (log-scale offsets, bound ln 1000 each): the edges of the diacetyl routes to RIS, RIVR and RMDL, the edges from RMDR's strongest inhibitory partners onto RMDR, and the strongest
excitatory afferents of RIVR, RIS, RMDL and RMFL. RMDR's channel coordinates and the RIAR -> RMDR edge (the stop path) are not changed.
The machinery is that of E154 (exact per-part gradients, projection that keeps the guards from rising, batched line search over candidates with their own re-anchored start states, validation on the real protocols
with rollback). The gate thresholds are those of the base network; outcomes are decided only by the real-protocol validation.
"""
import argparse
import math
from pathlib import Path
import sys

import numpy as np

from scripts import benchmark_gpu_rollout as bg
from scripts import gradient_fit as gf

H_START, H_RUN, H_HOLD, H_STOP = .62, .64, .40, .40
COLUMN = 4
BOUND = math.log(1000.)
ROUTE_TARGETS = ('RIS', 'RIVR', 'RMDL')
INHIBITORY_CELLS = ('RIVR', 'RIS', 'RMDL', 'RMFL')
INH_PARTNERS, EXC_PARTNERS = 6, 8


def edge_coordinates(masks, edges, ids, bound=BOUND, seen=None):
    """Fit coordinates (joint-fit vector indices) for the chemical edges (post, pre) that exist and are not in seen."""
    chem = np.asarray(masks['chemical'], bool)
    n_chan = int(np.asarray(masks['channels'], bool).sum())
    lookup = {(int(p), int(q)): k for k, (p, q) in enumerate(zip(*np.nonzero(chem)))}
    seen = set() if seen is None else seen
    out = []
    for post, pre in edges:
        k = lookup.get((int(post), int(pre)))
        if k is None or n_chan + k in seen:
            continue
        seen.add(n_chan + k)
        out.append(dict(kind='edge', index=n_chan + k, bound=bound, label=f'{ids[pre]}->{ids[post]}'))
    return out


def segments():
    return dict(
        start=dict(world='nominal', start='n57', t0=57.4, t1=61.4, gate=dict(kind='floor_mean', window=(60., 61.), target=H_START)),
        runh=dict(world='stop-blocked', start='c57', t0=57.4, t1=66., gate=dict(kind='floor_min', window=(58., 66.), target=H_RUN)),
        hold=dict(world='start-blocked', start='n57', t0=57.4, t1=66., gate=dict(kind='ceil_max', window=(58., 66.), target=H_HOLD)),
        stop=dict(world='nominal', start='n40', t0=40., t1=52., gate=dict(kind='ceil_mean', window=(50., 52.), target=H_STOP)),
        nocue=dict(world='no-cue', start='c57', t0=57.4, t1=67.4, window=(62., 67.4), freq_window=(62., 67.4)))


def make_problem(table, index, start_weight=1., run_weight=1.):
    return dict(table=table, segments=segments(), weights=dict(start=start_weight, runh=run_weight, hold=0., stop=0., nocue=0., nocuef=0.), guards=('hold', 'stop', 'nocue'),
                probe=dict(index=index, column=COLUMN))


def build_table(env):
    from r_elegans.brain.conductance_network import network_synapses
    from scripts import rmdr_inputs as ri
    ids = list(env['masks']['ids'])
    fixed, config = env['run_ctx']['fixed'], env['run_ctx']['config']
    chemical = np.asarray(network_synapses(env['params0'], fixed, config)[0])
    rev = np.asarray(fixed.synapse_reversal_mV)
    rmdr = ids.index('RMDR')
    edges = []
    for name in ROUTE_TARGETS:
        route = env['routes'].get(name)
        if route:
            edges += [tuple(e) for e in list(route['hop1']) + list(route['later'])]
    row = lambda c: (chemical[c], rev[c] if rev.ndim == 2 else rev)
    edges += [(rmdr, ids.index(r['name'])) for r in ri.partner_table(*row(rmdr), ids, k=INH_PARTNERS)['inhibitory']]
    for cell in INHIBITORY_CELLS:
        c = ids.index(cell)
        edges += [(c, ids.index(r['name'])) for r in ri.partner_table(*row(c), ids, k=EXC_PARTNERS)['excitatory']]
    return edge_coordinates(env['masks'], edges, ids), ids.index('RMDR')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--snapshots', type=Path, required=True, help='snapshots.npz of the base network (states n40, n57, c57 and the reference swings)')
    p.add_argument('--minutes', type=float, default=180.)
    p.add_argument('--lr', type=float, default=.02, help='first centre of the step-size ladder (z norm)')
    p.add_argument('--max-step', type=float, default=.25)
    p.add_argument('--zmax', type=float, default=3.)
    p.add_argument('--validate-every', type=int, default=3)
    p.add_argument('--start-weight', type=float, default=1.)
    p.add_argument('--run-weight', type=float, default=1.)
    a = p.parse_args()
    env = bg.setup(a.run_dir)
    table, index = build_table(env)
    print('coordinates', len(table), flush=True)
    problem = make_problem(table, index, a.start_weight, a.run_weight)
    out = gf.fit(env, a.snapshots, a.out_dir, a.minutes, a.lr, 100000, validate_every=a.validate_every, zmax=a.zmax, problem=problem, max_step=a.max_step)
    print(out)
    return 0


if __name__ == '__main__':
    sys.exit(main())

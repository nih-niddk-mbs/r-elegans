"""E162: can the start cue move RMDR's slow gate across its threshold by scaling edges? A forward scan, no fitting.

From E161: at rest the diacetyl cue changes RMDR's excitatory conductance by +0.002 nS (RIAR) and its inhibitory conductance by 0; RMDR's inhibitory partners are small (RIVR 0.0042, RIS 0.0033, RMDL 0.0025, RMFL 0.0021 nS ...).
E160: the gate (index 4, SHK-1 inactivation) must rise from 0.272 above about 0.53 to start; on the running worm it must stay above about 0.60.
This scans two multipliers on top of the E146 best parameters (the saved states of the base network at 57.4 s are the starting points):
  s1  the chemical edges from RMDR's strongest inhibitory partners onto RMDR
  s2  every edge of the diacetyl routes to RIS and to RIVR (hop 1 and later hops)
For each (s1, s2), 14 s runs from 57.4 s in three conditions, recording the RMDR gate, RMDR voltage and the joint swing of the last 3 s:
  start_at_rest    nominal world from the stopped state (diacetyl cue 58-60 s): gate at 60 s, gate maximum 58-66 s, outcome
  start_blocked    start-blocked world from the stopped state (no cue): the gate must not rise (no spontaneous revival)
  on_running       stop-blocked world from the running state (diacetyl cue only): gate minimum 58-66 s, outcome (the gait must survive)
The starting states are those of the base network, not of each scaled network (as in E154), so the first seconds are an approximation; outcomes are the 14 s result only.
"""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

from scripts import attractor_probe as ap
from scripts import benchmark_gpu_rollout as bg
from scripts import gradient_fit as gf

DT, CHUNK = gf.DT, gf.CHUNK
T0 = 57.4
S1 = (1., 3., 10., 30., 100.)
S2 = (1., 3., 10., 30.)
COLUMN = 4
INH_PARTNERS = 6


def h_chunk(step, idx, column=COLUMN, length=CHUNK):
    """Batched chunk returning (state, (joint angles, gate, voltage)) with the gate and voltage of neuron idx at every step."""
    import jax

    def chunk(state, params, gains):
        def body(s, _):
            s, o = step(s, params, gains)
            brain = s.brain_body.brain
            return s, (o[1], brain.gates[idx, column], brain.voltage_mV[idx])
        return jax.lax.scan(body, state, None, length=length)
    return jax.jit(jax.vmap(chunk))


def window(t, a, b):
    return (t >= a - 1e-9) & (t < b - 1e-9)


def summarize(t, h, v, ptp_last, ref, kind):
    """Per candidate summary of one condition; h, v are (batch, steps)."""
    out = []
    outcome = ap.classify(ptp_last, ref)
    k60 = int(np.argmin(np.abs(t - 60.)))
    w = window(t, 58., 66.)
    for i in range(len(h)):
        row = dict(outcome=str(outcome[i]), ptp_last=float(ptp_last[i]), h_end=float(h[i][-1]))
        if kind == 'on_running':
            row.update(h_min=float(h[i][w].min()), h_max=float(h[i][w].max()), v_max=float(v[i][w].max()))
        elif kind == 'stop':
            row.update(h_52=float(h[i][window(t, 50., 52.)].mean()), v_52=float(v[i][window(t, 50., 52.)].mean()))
        else:
            row.update(h_at_60=float(h[i][k60]), h_max=float(h[i][w].max()), v_at_60=float(v[i][k60]))
        out.append(row)
    return out


def run_condition(env, world, state0, params_list, idx, ref, seconds, kind, t0=T0):
    import jax.numpy as jnp
    nb = len(params_list)
    run = env['make_run'](world)
    chunk = h_chunk(run.liquid_step, idx)
    params = bg.stack_trees(params_list)
    state = bg.broadcast_tree(state0, nb)
    gains_b = jnp.broadcast_to(jnp.asarray(env['gains']), (nb, 3))
    hs, vs, last = [], [], []
    per = int(round(3./(CHUNK*DT)))
    for i in range(int(round(seconds/(CHUNK*DT)))):
        state, (a, h, v) = chunk(state, params, gains_b)
        hs.append(np.asarray(h))
        vs.append(np.asarray(v))
        last = (last + [np.asarray(a)])[-per:]
    h, v = np.concatenate(hs, axis=1), np.concatenate(vs, axis=1)
    t = t0 + (np.arange(h.shape[1]) + 1)*DT
    a = np.concatenate(last, axis=1)
    return summarize(t, h, v, (a.max(axis=1) - a.min(axis=1)).max(axis=1), ref, kind)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--attractor-dir', type=Path, required=True)
    p.add_argument('--snapshots', type=Path, required=True, help='snapshots.npz of the base network (states n57 and c57)')
    p.add_argument('--seconds', type=float, default=14.)
    p.add_argument('--s1', default=','.join(str(x) for x in S1), help='comma-separated multipliers on the inhibitory partner edges onto RMDR')
    p.add_argument('--s2', default=','.join(str(x) for x in S2), help='comma-separated multipliers on the diacetyl route edges to RIS and RIVR')
    p.add_argument('--chain', type=Path, help='path_audit.json: scale the edges of the chain to --target (s2) and the edge target -> RMDR (s1) instead of the route edges and the inhibitory partners')
    p.add_argument('--target', help='target cell of the chain in --chain')
    p.add_argument('--path', help='explicit chain of cells, comma-separated (for example RIAR,RIVR): scale its edges (s2) and the edge from its last cell onto RMDR (s1)')
    p.add_argument('--extra', help='cell whose edge onto RMDR is scaled by s3 (for example OLLR, a NaCl-driven afferent)')
    p.add_argument('--s3', default='1', help='comma-separated multipliers on the --extra -> RMDR edge')
    a = p.parse_args()
    from r_elegans.brain.conductance_network import network_synapses
    from scripts import gait_route as gr
    from scripts import rmdr_inputs as ri
    env = bg.setup(a.run_dir)
    ids = list(env['masks']['ids'])
    target = ids.index('RMDR')
    fixed, config = env['run_ctx']['fixed'], env['run_ctx']['config']
    chemical = np.asarray(network_synapses(env['params0'], fixed, config)[0])
    rev = np.asarray(fixed.synapse_reversal_mV)
    table = ri.partner_table(chemical[target], rev[target] if rev.ndim == 2 else rev, ids, k=INH_PARTNERS)
    inh_edges = [(target, ids.index(r['name'])) for r in table['inhibitory']]
    route_edges = sorted({tuple(e) for name in ('RIS', 'RIVR') if env['routes'].get(name) for e in list(env['routes'][name]['hop1']) + list(env['routes'][name]['later'])})
    if a.chain or a.path:
        names = a.path.split(',') if a.path else json.loads(a.chain.read_text())[a.target]['names']
        a.target = names[-1]
        route_edges = [(ids.index(b), ids.index(c)) for c, b in zip(names[:-1], names[1:])]
        inh_edges = [(target, ids.index(a.target))]
        print('chain', names, flush=True)
    print('inhibitory partners scaled (s1):', [ids[e[1]] for e in inh_edges], flush=True)
    print('route edges scaled (s2):', len(route_edges), flush=True)
    states, _ = gf.load_states(a.snapshots, env['run'].start_state(), names=('n40', 'n57', 'c57'))
    ref = json.loads((a.attractor_dir/'persist.json').read_text())['running'][-1]['ptp_max_rad']
    combos = [(s1, s2, s3) for s1 in (float(x) for x in a.s1.split(',')) for s2 in (float(x) for x in a.s2.split(',')) for s3 in (float(x) for x in a.s3.split(','))]
    extra_edges = [(target, ids.index(a.extra))] if a.extra else []
    params_list = []
    for s1, s2, s3 in combos:
        vec = np.zeros(env['jspec'].size)
        if s1 != 1.:
            vec = vec + np.asarray(gr.edge_offsets(env['masks'], inh_edges, math.log(s1)))
        if s2 != 1. and route_edges:
            vec = vec + np.asarray(gr.edge_offsets(env['masks'], route_edges, math.log(s2)))
        if s3 != 1. and extra_edges:
            vec = vec + np.asarray(gr.edge_offsets(env['masks'], extra_edges, math.log(s3)))
        params_list.append(env['apply'](env['params0'], vec, env['jspec']))
    idx = target
    res = dict(combos=combos, inhibitory_partners=[ids[e[1]] for e in inh_edges], route_edges=len(route_edges))
    res['start_at_rest'] = run_condition(env, 'nominal', states['n57'], params_list, idx, ref, a.seconds, 'start')
    res['start_blocked'] = run_condition(env, 'start-blocked', states['n57'], params_list, idx, ref, a.seconds, 'start')
    res['on_running'] = run_condition(env, 'stop-blocked', states['c57'], params_list, idx, ref, a.seconds, 'on_running')
    res['stop'] = run_condition(env, 'nominal', states['n40'], params_list, idx, ref, 14., 'stop', t0=40.)
    (a.attractor_dir/('latch_scan_%s.json' % ('_'.join(names) + ('_x' + a.extra if a.extra else '')) if (a.chain or a.path) else 'latch_scan.json')).write_text(json.dumps(res, indent=1))
    print('s1 (inh->RMDR)  s2 (routes)  s3 (extra) | start at rest: h@60 hmax hend V@60 outcome | no cue: hmax hend outcome | on running: hmin hend outcome | stop cue: h@50-52 outcome')
    for i, (s1, s2, s3) in enumerate(combos):
        r, b, g, s = res['start_at_rest'][i], res['start_blocked'][i], res['on_running'][i], res['stop'][i]
        print('%6g %6g %6g | %.3f %.3f %.3f %6.1f %-8s | %.3f %.3f %-8s | %.3f %.3f %-8s | %.3f %-8s' % (s1, s2, s3, r['h_at_60'], r['h_max'], r['h_end'], r['v_at_60'], r['outcome'], b['h_max'], b['h_end'], b['outcome'], g['h_min'], g['h_end'], g['outcome'], s['h_52'], s['outcome']))
    return 0


if __name__ == '__main__':
    sys.exit(main())
